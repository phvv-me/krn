# KernelBench level 1, problem 76 in Julia: a 1D convolution with stride 3 and dilation 4 as an implicit GEMM of samples by output channels over
# (input channel, kernel tap). Four simdgroups compute a 64 by 64 block, each 16-wide step gathering the input tile into threadgroup memory
# through a table built in Job, and multiplying 8 by 8 fragments with weights from device memory. Channels-first C-order input is Julia's
# (L, 1, 1, C, N). Stride 3, padding 0, dilation 4, from the folder's _torch.py.

share("backend", "device_shared")

const TILE = 16
const BLOCK = 4 * TILE
const STEP = 16
const STRIDE, PADDING, DILATION = (1, 1, 3), (0, 0, 0), (1, 1, 4)

share("outer_muladd")

struct Job{X,W,T,Y}
    x::X
    w::W
    tab::T
    y::Y
end

share("gather_volume", "conv_gemm")

extent(size, pad, dil, k, st) = (size + 2 * pad - dil * (k - 1) - 1) ÷ st + 1

share("reduction_table", "padded_weights")

Job(work, constants::AbstractDict) = begin
    n, c, o, k, l = (parse(Int, constants[key]) for key in ("batch", "in_channels", "out_channels", "kernel", "length"))
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), l, 1, 1, c, n))
    wt = Dev(padded_weights(joinpath(work, "in", "w.bin"), c * k, o))
    ol = extent(l, PADDING[3], DILATION[3], k, STRIDE[3])
    Job(x, wt, Dev(reduction_table(c, 1, 1, k, l, 1, 1)), similar(x, Float32, ol, 1, 1, o, n))
end

share("write_y")