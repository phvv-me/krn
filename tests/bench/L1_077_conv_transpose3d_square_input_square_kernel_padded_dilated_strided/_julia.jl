# KernelBench level 1, problem 77 in Julia: a 3D transposed convolution with a cubic 3 by 3 by 3 kernel, stride 2, padding 1, dilation 2, one group.
# Each stride phase of the output reads only the taps that reach it, so a phase is a forward convolution over a zero-padded input, with no bounds
# test and no divisibility test: an implicit GEMM of phase positions by output channels over (input channel, reaching tap). Four simdgroups compute a
# 64 by 64 block with weights from device memory. Channels-first C-order input is Julia's (W, H, D, C, N); constants are torch's (D, H, W) order.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    shared(T, dims) = MtlThreadGroupArray(T, dims)
    sync() = threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const TILE = 16
const BLOCK = 4 * TILE
const STEP = 16
const STRIDE, PADDING, OUT_PADDING, DILATION, GROUPS = (2, 2, 2), (1, 1, 1), (0, 0, 0), (2, 2, 2), 1

@inline outer_muladd(acc, a, b) = ntuple(i -> ntuple(j -> muladd(a[i], b[j], acc[i][j]), 4), 4)

# One transposed-convolution axis in Julia's order (W, H, D): input extent n, kernel taps k, stride st, padding pd, dilation dil, output padding op.
struct Axis
    n::Int
    k::Int
    st::Int
    pd::Int
    dil::Int
    op::Int
end

out_extent(a::Axis) = (a.n - 1) * a.st - 2 * a.pd + a.dil * (a.k - 1) + a.op + 1
# Input offset of the furthest tap, the padding the input needs in front.
reach(a::Axis) = ((a.k - 1) * a.dil) ÷ a.st
# Sub-grid position of the first output of phase r that is at or after zero.
origin(a::Axis, r) = cld(a.pd - r, a.st)
# Sub-grid positions of phase r whose outputs lie inside the output extent.
subgrid(a::Axis, r) = max(0, fld(out_extent(a) - 1 + a.pd - r, a.st) - origin(a, r) + 1)
# Taps reaching phase r, each with its input offset m from the phase's first position.
taps(a::Axis, r) = [(t, (t * a.dil) ÷ a.st) for t in 0:a.k - 1 if (t * a.dil) % a.st == r]
# Padded input extent: the reach in front, then the furthest sub-grid position of any phase.
padded(a::Axis) = reach(a) + max(a.n, maximum(origin(a, r) + subgrid(a, r) for r in 0:a.st - 1))
# A residue some axis reaches with no tap has no GEMM: its outputs are written as zeros by zero_fill!.
reachable(axes, r) = all(!isempty(taps(a, r[i])) for (i, a) in enumerate(axes))

# One stride phase of one group. Sub-grid position j reads the padded input at origin + j and writes the output at off + step * j.
struct Sub
    dims::NTuple{3,Int32}
    origin::NTuple{3,Int32}
    off::NTuple{3,Int32}
    step::NTuple{3,Int32}
    cout::Int32
    cout_g::Int32
end

struct Part{T,W}
    tab::T
    w::W
    sub::Sub
end

struct Job{X,Y,P,Z}
    x::X
    y::Y
    parts::Vector{P}
    zmask::Z
end

const THREADS = 256

# Writes zeros at the outputs no tap reaches (zmask is 1 there), one thread per output element.
function zero_fill!(y, zmask)
    i = (Int(wid().x) - 1) * THREADS + Int(lid().x)
    if i <= length(y) && zmask[(i - 1) % (size(y, 1) * size(y, 2) * size(y, 3)) + 1] != 0
        @inbounds y[i] = 0f0
    end
    return nothing
end

# Sub-grid position (img, jx, jy, jz) of pixel p, batch major over the sub-grid plane of one image.
@inline function locate(p, plane, sub::Sub)
    img, q = divrem(p, plane)
    jz, qq = divrem(q, Int(sub.dims[1]) * Int(sub.dims[2]))
    jy, jx = divrem(qq, Int(sub.dims[1]))
    return img, jx, jy, jz
end

# Linear index of the padded input at a sub-grid position, channel zero; the reduction table adds the channel and tap offsets.
@inline function input_base(x, sub::Sub, img, jx, jy, jz)
    w, h, d = size(x, 1), size(x, 2), size(x, 3)
    xx, xy, xz = Int(sub.origin[1]) + jx, Int(sub.origin[2]) + jy, Int(sub.origin[3]) + jz
    return xx + w * (xy + h * (xz + d * size(x, 4) * img))
end

# Linear index of the output at a sub-grid position and output channel co.
@inline function output_index(y, sub::Sub, img, jx, jy, jz, co)
    ox = Int(sub.off[1]) + Int(sub.step[1]) * jx
    oy = Int(sub.off[2]) + Int(sub.step[2]) * jy
    oz = Int(sub.off[3]) + Int(sub.step[3]) * jz
    return ox + size(y, 1) * (oy + size(y, 2) * (oz + size(y, 3) * (co + size(y, 4) * img))) + 1
end

@static if Sys.isapple()
    @inline mma(acc, a, b) = ntuple(idx -> simdgroup_multiply_accumulate(a[(idx - 1) % 4 + 1], b[(idx - 1) ÷ 4 + 1], acc[idx]), Val(16))

    function conv!(y, x, w, tab, sub::Sub)
        t = Int(lid().x) - 1
        sg = t ÷ 32
        r0, c0 = 32 * (sg % 2), 32 * (sg ÷ 2)
        p0, m0 = (Int(wid().x) - 1) * 64, (Int(wid().y) - 1) * 64
        plane = prod(Int.(sub.dims))
        pixels = Int(size(x, 5)) * plane
        ps = shared(Float32, (64 + 4, 16))
        scratch = shared(Float32, (8, 32))
        acc = ntuple(_ -> ntuple(_ -> VecElement{Float32}(0f0), Val(64)), Val(16))
        bn = t % 64
        p = p0 + bn
        img, jx, jy, jz = locate(p, plane, sub)
        base = input_base(x, sub, img, jx, jy, jz)
        for k0 in 0:STEP:length(tab) - 1
            for r in 0:7
                e = t + 128 * r
                bk = e ÷ 64
                v = p < pixels ? @inbounds(x[base + tab[k0 + bk + 1] + 1]) : 0f0
                @inbounds ps[bn + 1, bk + 1] = v
            end
            sync()
            for ks in 0:8:STEP - 1
                a = ntuple(i -> simdgroup_load(ps, (r0 + 8 * (i - 1) + 1, ks + 1)), Val(4))
                b = ntuple(j -> simdgroup_load(w, (k0 + ks + 1, m0 + c0 + 8 * (j - 1) + 1)), Val(4))
                acc = mma(acc, a, b)
            end
            sync()
        end
        for idx in 1:16
            ti, tj = (idx - 1) % 4 + 1, (idx - 1) ÷ 4 + 1
            row0 = p0 + r0 + 8 * (ti - 1)
            col0 = m0 + c0 + 8 * (tj - 1)
            simdgroup_barrier(Metal.MemoryFlagThreadGroup)
            simdgroup_store(acc[idx], scratch, (1, 8 * sg + 1))
            simdgroup_barrier(Metal.MemoryFlagThreadGroup)
            for r in 0:1
                e = t % 32 + 32 * r
                i, j = e % 8, e ÷ 8
                pp, co = row0 + i, col0 + j
                if pp < pixels && co < sub.cout_g
                    img2, jx2, jy2, jz2 = locate(pp, plane, sub)
                    @inbounds y[output_index(y, sub, img2, jx2, jy2, jz2, Int(sub.cout) + co)] = scratch[i + 1, 8 * sg + j + 1]
                end
            end
        end
        return nothing
    end

    function launch!(job::Job)
        launch(zero_fill!, THREADS, cld(length(job.y), THREADS), job.y, job.zmask)
        for part in job.parts
            pixels = Int(size(job.x, 5)) * prod(Int.(part.sub.dims))
            if pixels > 0
                launch(conv!, 128, (cld(pixels, 64), cld(part.sub.cout_g, 64)), job.y, job.x, part.w, part.tab, part.sub)
            end
        end
        return job
    end
else
    function conv!(y, x, w, tab, sub::Sub)
        tx, ty = lid().x, lid().y
        t = tx + TILE * (ty - 1) - 1
        m0, p0 = (wid().y - 1) * BLOCK, (wid().x - 1) * BLOCK
        plane = prod(Int.(sub.dims))
        pixels = Int(size(x, 5)) * plane
        ps = shared(Float32, (BLOCK, STEP))
        ws = shared(Float32, (STEP, BLOCK))
        acc = ntuple(_ -> ntuple(_ -> 0f0, 4), 4)
        bn = t % BLOCK
        p = p0 + bn
        img, jx, jy, jz = locate(p, plane, sub)
        base = input_base(x, sub, img, jx, jy, jz)
        for k0 in 0:STEP:length(tab) - 1
            for r in 0:3
                e = t + TILE * TILE * r
                am, ak = e ÷ STEP, e % STEP
                @inbounds ws[ak + 1, am + 1] = w[k0 + ak + 1, m0 + am + 1]
                bk = e ÷ BLOCK
                v = p < pixels ? @inbounds(x[base + tab[k0 + bk + 1] + 1]) : 0f0
                @inbounds ps[bn + 1, bk + 1] = v
            end
            sync()
            for kk in 1:STEP
                a = ntuple(i -> @inbounds(ps[tx + TILE * (i - 1), kk]), 4)
                b = ntuple(j -> @inbounds(ws[kk, ty + TILE * (j - 1)]), 4)
                acc = outer_muladd(acc, a, b)
            end
            sync()
        end
        for i in 1:4, j in 1:4
            p = p0 + tx - 1 + TILE * (i - 1)
            co = m0 + ty - 1 + TILE * (j - 1)
            if p < pixels && co < sub.cout_g
                img, jx, jy, jz = locate(p, plane, sub)
                @inbounds y[output_index(y, sub, img, jx, jy, jz, Int(sub.cout) + co)] = acc[i][j]
            end
        end
        return nothing
    end

    function launch!(job::Job)
        launch(zero_fill!, THREADS, cld(length(job.y), THREADS), job.y, job.zmask)
        for part in job.parts
            pixels = Int(size(job.x, 5)) * prod(Int.(part.sub.dims))
            if pixels > 0
                launch(conv!, (TILE, TILE), (cld(pixels, BLOCK), cld(part.sub.cout_g, BLOCK), 1), job.y, job.x, part.w, part.tab, part.sub)
            end
        end
        return job
    end
end

# The phase r of group g: reduction rows are (input channel, reaching tap), padded to 16 rows with zero weights when no tap reaches the phase.
function part(axes::NTuple{3,Axis}, wf, r::NTuple{3,Int}, g::Int, ipg::Int, opg::Int)
    tw, th, td = (taps(axes[a], r[a]) for a in 1:3)
    xs = padded.(axes)
    lo = reach.(axes)
    kg = [(c, a, b, e) for c in 0:ipg - 1 for a in tw for b in th for e in td]
    tab = zeros(Int32, max(STEP, cld(length(kg), STEP) * STEP))
    wmat = zeros(Float32, length(tab), cld(opg, BLOCK) * BLOCK)
    for (i, (c, (tx, mx), (ty, my), (tz, mz))) in enumerate(kg)
        ch = g * ipg + c
        tab[i] = ch * prod(xs) + (lo[1] - mx) + xs[1] * (lo[2] - my) + xs[1] * xs[2] * (lo[3] - mz)
        wmat[i, 1:opg] = wf[tx + 1, ty + 1, tz + 1, :, ch + 1]
    end
    origins = ntuple(a -> origin(axes[a], r[a]), 3)
    sub = Sub(
        ntuple(a -> Int32(subgrid(axes[a], r[a])), 3),
        Int32.(origins),
        ntuple(a -> Int32(r[a] - axes[a].pd + axes[a].st * origins[a]), 3),
        ntuple(a -> Int32(axes[a].st), 3),
        Int32(g * opg),
        Int32(opg),
    )
    return Part(Dev(tab), Dev(wmat), sub)
end

Job(work, constants::AbstractDict) = begin
    n, c, o = (parse(Int, constants[key]) for key in ("batch", "in_channels", "out_channels"))
    kd, kh, kw, d, h, w = (parse(Int, constants[key]) for key in ("kernel_d", "kernel_h", "kernel_w", "depth", "height", "width"))
    axes = Axis.((w, h, d), (kw, kh, kd), reverse(STRIDE), reverse(PADDING), reverse(DILATION), reverse(OUT_PADDING))
    ipg, opg = c ÷ GROUPS, o ÷ GROUPS
    lo, xs = reach.(axes), padded.(axes)
    xhost = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), w, h, d, c, n)
    xp = zeros(Float32, xs..., c, n)
    xp[lo[1] + 1:lo[1] + w, lo[2] + 1:lo[2] + h, lo[3] + 1:lo[3] + d, :, :] = xhost
    wf = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "w.bin")))), kw, kh, kd, opg, c)
    x = Dev(xp)
    parts = [part(axes, wf, r, g, ipg, opg) for r in Iterators.product(0:axes[1].st - 1, 0:axes[2].st - 1, 0:axes[3].st - 1) if reachable(axes, r) for g in 0:GROUPS - 1]
    zmask = Float32[reachable(axes, ntuple(a -> mod(p[a] - 1 + axes[a].pd, axes[a].st), 3)) ? 0f0 : 1f0 for p in CartesianIndices(out_extent.(axes))]
    Job(x, similar(x, Float32, out_extent.(axes)..., o, n), parts, Dev(zmask))
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
