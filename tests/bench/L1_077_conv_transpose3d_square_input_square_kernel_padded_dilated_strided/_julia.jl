# KernelBench level 1, problem 77 in Julia: a 3D transposed convolution with a cubic 3 by 3 by 3 kernel, stride 2, padding 1, dilation 2, one group.
# Each stride phase of the output reads only the taps that reach it, so a phase is a forward convolution over a zero-padded input, with no bounds
# test and no divisibility test: an implicit GEMM of phase positions by output channels over (input channel, reaching tap). Four simdgroups compute a
# 64 by 64 block with weights from device memory. Channels-first C-order input is Julia's (W, H, D, C, N); constants are torch's (D, H, W) order.

share("backend", "device_shared")

const TILE = 16
const BLOCK = 4 * TILE
const STEP = 16
const STRIDE, PADDING, OUT_PADDING, DILATION, GROUPS = (2, 2, 2), (1, 1, 1), (0, 0, 0), (2, 2, 2), 1

share("outer_muladd")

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

share("part_index", "conv_part_gemm_dilated", "part")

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

share("write_y")