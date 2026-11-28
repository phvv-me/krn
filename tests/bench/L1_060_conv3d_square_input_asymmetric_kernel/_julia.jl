# KernelBench level 1, problem 60 in Julia: a 3D convolution of a cubic volume with an asymmetric 3 by 5 by 7 kernel, as an implicit GEMM of
# voxels by output channels over (input channel, kernel depth, kernel row, kernel column). Four simdgroups compute a 64 by 64 block, each 16-wide
# step gathering the input tile into threadgroup memory through a table built in Job, and multiplying 8 by 8 fragments with weights from device
# memory. Channels-first C-order input is Julia's (W, H, D, C, N). Stride 1, padding 0, dilation 1, from the folder's _torch.py.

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
const STRIDE, PADDING, DILATION = (1, 1, 1), (0, 0, 0), (1, 1, 1)

@inline outer_muladd(acc, a, b) = ntuple(i -> ntuple(j -> muladd(a[i], b[j], acc[i][j]), 4), 4)

struct Job{X,W,T,Y}
    x::X
    w::W
    tab::T
    y::Y
end

# Without padding every window lies inside the volume, so the gather is one table load and one add; padded geometry tests the bounds.
@inline function gather(x, tab, kg, base, iz0, iy0, ix0, width, height, depth_in)
    if PADDING[1] == 0 && PADDING[2] == 0 && PADDING[3] == 0
        return @inbounds(x[base + tab[1, kg + 1] + 1])
    end
    iz = iz0 + tab[2, kg + 1]
    iy = iy0 + tab[3, kg + 1]
    ix = ix0 + tab[4, kg + 1]
    return 0 <= iz < depth_in && 0 <= iy < height && 0 <= ix < width ? @inbounds(x[base + tab[1, kg + 1] + 1]) : 0f0
end

@static if Sys.isapple()
    @inline mma(acc, a, b) = ntuple(idx -> simdgroup_multiply_accumulate(a[(idx - 1) % 4 + 1], b[(idx - 1) ÷ 4 + 1], acc[idx]), Val(16))

    function conv!(y, x, w, tab)
        t = Int(lid().x) - 1
        sg = t ÷ 32
        r0, c0 = 32 * (sg % 2), 32 * (sg ÷ 2)
        p0, m0 = (Int(wid().x) - 1) * 64, (Int(wid().y) - 1) * 64
        ow, oh, od = Int(size(y, 1)), Int(size(y, 2)), Int(size(y, 3))
        plane = ow * oh * od
        cout = Int(size(y, 4))
        pixels = Int(size(y, 5)) * plane
        width, height, depth_in, cin = Int(size(x, 1)), Int(size(x, 2)), Int(size(x, 3)), Int(size(x, 4))
        depth = Int(size(tab, 2))
        ps = shared(Float32, (64 + 4, 16))
        scratch = shared(Float32, (8, 32))
        acc = ntuple(_ -> ntuple(_ -> VecElement{Float32}(0f0), Val(64)), Val(16))
        bn = t % 64
        p = p0 + bn
        img, q = divrem(p, plane)
        z, qq = divrem(q, ow * oh)
        oy, ox = divrem(qq, ow)
        iz0, iy0, ix0 = z * STRIDE[1] - PADDING[1], oy * STRIDE[2] - PADDING[2], ox * STRIDE[3] - PADDING[3]
        base = img * width * height * depth_in * cin + iz0 * width * height + iy0 * width + ix0
        for k0 in 0:STEP:size(w, 1) - 1
            for r in 0:7
                e = t + 128 * r
                bk = e ÷ 64
                kg = k0 + bk
                v = p < pixels && kg < depth ? gather(x, tab, kg, base, iz0, iy0, ix0, width, height, depth_in) : 0f0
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
                if pp < pixels && co < cout
                    img2, q2 = divrem(pp, plane)
                    @inbounds y[q2 + plane * (co + cout * img2) + 1] = scratch[i + 1, 8 * sg + j + 1]
                end
            end
        end
        return nothing
    end

    function launch!(job::Job)
        pixels = length(job.y) ÷ size(job.y, 4)
        launch(conv!, 128, (cld(pixels, 64), cld(size(job.y, 4), 64)), job.y, job.x, job.w, job.tab)
        return job
    end
else
    function conv!(y, x, w, tab)
        tx, ty = lid().x, lid().y
        t = tx + TILE * (ty - 1) - 1
        m0, p0 = (wid().y - 1) * BLOCK, (wid().x - 1) * BLOCK
        ow, oh, od = Int32(size(y, 1)), Int32(size(y, 2)), Int32(size(y, 3))
        plane = ow * oh * od
        cout = Int32(size(y, 4))
        pixels = Int32(size(y, 5)) * plane
        width, height, depth_in = Int32(size(x, 1)), Int32(size(x, 2)), Int32(size(x, 3))
        depth = Int32(size(tab, 2))
        ps = shared(Float32, (BLOCK, STEP))
        ws = shared(Float32, (STEP, BLOCK))
        acc = ntuple(_ -> ntuple(_ -> 0f0, 4), 4)
        bn = t % BLOCK
        p = p0 + bn
        img, q = divrem(Int32(p), plane)
        z, qq = divrem(q, ow * oh)
        oy, ox = divrem(qq, ow)
        iz0, iy0, ix0 = z * STRIDE[1] - PADDING[1], oy * STRIDE[2] - PADDING[2], ox * STRIDE[3] - PADDING[3]
        base = Int(img) * Int(width) * Int(height) * Int(depth_in) * Int(size(x, 4)) + Int(iz0) * Int(width) * Int(height) + Int(iy0) * Int(width) + Int(ix0)
        for k0 in 0:STEP:depth - 1
            for r in 0:3
                e = t + TILE * TILE * r
                am, ak = e ÷ STEP, e % STEP
                kk = k0 + ak
                @inbounds ws[ak + 1, am + 1] = m0 + am < cout && kk < depth ? w[kk + size(w, 1) * (m0 + am) + 1] : 0f0
                bk = e ÷ BLOCK
                kg = k0 + bk
                v = p < pixels && kg < depth ? gather(x, tab, kg, base, iz0, iy0, ix0, width, height, depth_in) : 0f0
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
            if p < pixels && co < cout
                img, q = divrem(Int32(p), plane)
                @inbounds y[q + plane * (co + cout * img) + 1] = acc[i][j]
            end
        end
        return nothing
    end

    function launch!(job::Job)
        pixels = length(job.y) ÷ size(job.y, 4)
        launch(conv!, (TILE, TILE), (cld(pixels, BLOCK), cld(size(job.y, 4), BLOCK), 1), job.y, job.x, job.w, job.tab)
        return job
    end
end

extent(size, pad, dil, k, st) = (size + 2 * pad - dil * (k - 1) - 1) ÷ st + 1

# Per reduction index (channel, kernel depth, kernel row, kernel column), in the weights' order: the offset of its input element from the
# first element of its voxel's window, and its depth, row and column offsets (for the bounds test).
function reduction_table(c, kd, kh, kw, width, height, depth_in)
    tab = Matrix{Int32}(undef, 4, c * kd * kh * kw)
    for kg in 0:c * kd * kh * kw - 1
        ch, rest = divrem(kg, kd * kh * kw)
        uz, rest2 = divrem(rest, kh * kw)
        uy, ux = divrem(rest2, kw)
        dz, dy, dx = uz * DILATION[1], uy * DILATION[2], ux * DILATION[3]
        tab[1, kg + 1] = ch * width * height * depth_in + dz * width * height + dy * width + dx
        tab[2, kg + 1] = dz
        tab[3, kg + 1] = dy
        tab[4, kg + 1] = dx
    end
    tab
end

# The weights as a (reduction, output channel) matrix, zero-padded to 16 reduction rows and 64 output channels.
padded_weights(path, depth, cout) = begin
    host = zeros(Float32, cld(depth, STEP) * STEP, cld(cout, BLOCK) * BLOCK)
    host[1:depth, 1:cout] = reshape(collect(reinterpret(Float32, read(path))), depth, cout)
    host
end

Job(work, constants::AbstractDict) = begin
    n, c, o = (parse(Int, constants[key]) for key in ("batch", "in_channels", "out_channels"))
    kd, kh, kw, d, h, w = (parse(Int, constants[key]) for key in ("kernel_d", "kernel_h", "kernel_w", "depth", "height", "width"))
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), w, h, d, c, n))
    wt = Dev(padded_weights(joinpath(work, "in", "w.bin"), c * kd * kh * kw, o))
    od = extent(d, PADDING[1], DILATION[1], kd, STRIDE[1])
    oh = extent(h, PADDING[2], DILATION[2], kh, STRIDE[2])
    ow = extent(w, PADDING[3], DILATION[3], kw, STRIDE[3])
    Job(x, wt, Dev(reduction_table(c, kd, kh, kw, w, h, d)), similar(x, Float32, ow, oh, od, o, n))
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
