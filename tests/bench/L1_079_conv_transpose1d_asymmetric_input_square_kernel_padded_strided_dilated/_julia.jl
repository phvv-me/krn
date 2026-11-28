# KernelBench level 1, problem 79 in Julia: a 1D transposed convolution with a kernel of 3, stride 2, padding 1, dilation 2, one group.
# Each stride phase of the output reads only the taps that reach it, so a phase is a forward convolution over a zero-padded input, with no bounds
# test and no divisibility test: an implicit GEMM of phase positions by output channels over (input channel, reaching tap). Four simdgroups compute a
# 64 by 64 block with weights from device memory. Channels-first C-order input is Julia's (L, 1, 1, C, N); constants are torch's (D, H, W) order.

share("backend", "device_shared")

const TILE = 16
const BLOCK = 4 * TILE
const STEP = 16
const STRIDE, PADDING, OUT_PADDING, DILATION, GROUPS = (1, 1, 2), (0, 0, 1), (0, 0, 0), (1, 1, 2), 1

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

share("axis")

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

struct Job{X,Y,P}
    x::X
    y::Y
    parts::Vector{P}
end

share("part_index", "conv_part_gemm", "part")

Job(work, constants::AbstractDict) = begin
    n, c, o, k, l = (parse(Int, constants[key]) for key in ("batch", "in_channels", "out_channels", "kernel", "length"))
    kh, kd, h, d = 1, 1, 1, 1
    axes = Axis.((l, h, d), (k, kh, kd), reverse(STRIDE), reverse(PADDING), reverse(DILATION), reverse(OUT_PADDING))
    ipg, opg = c ÷ GROUPS, o ÷ GROUPS
    lo, xs = reach.(axes), padded.(axes)
    xhost = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), l, h, d, c, n)
    xp = zeros(Float32, xs..., c, n)
    xp[lo[1] + 1:lo[1] + l, lo[2] + 1:lo[2] + h, lo[3] + 1:lo[3] + d, :, :] = xhost
    wf = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "w.bin")))), k, kh, kd, opg, c)
    x = Dev(xp)
    parts = [part(axes, wf, r, g, ipg, opg) for r in Iterators.product(0:axes[1].st - 1, 0:axes[2].st - 1, 0:axes[3].st - 1) for g in 0:GROUPS - 1]
    Job(x, similar(x, Float32, out_extent.(axes)..., o, n), parts)
end

share("write_y")