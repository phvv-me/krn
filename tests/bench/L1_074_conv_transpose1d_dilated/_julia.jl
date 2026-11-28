# KernelBench level 1, problem 74 in Julia: a 1D transposed convolution with dilation 3, stride 1, padding 0, output padding 0, one group. Job
# zero-pads the input by (kernel - 1) * dilation and flips the kernel, so the transposed convolution is a forward convolution with no bounds test,
# as an implicit GEMM of samples by output channels over (input channel, kernel tap). Four simdgroups compute a 64 by 64 block with weights from
# device memory. Channels-first C-order input is Julia's (L, 1, 1, C, N). Stride 1, padding 0, dilation 3, from the folder's _torch.py.

share("backend", "device_shared")

const TILE = 16
const BLOCK = 4 * TILE
const STEP = 16
const STRIDE, PADDING, DILATION = (1, 1, 1), (0, 0, 0), (1, 1, 3)
const TRANSPOSED_PADDING, OUT_PADDING = (0, 0, 0), (0, 0, 0)

share("outer_muladd")

struct Job{X,W,T,Y}
    x::X
    w::W
    tab::T
    y::Y
end

share("gather_volume", "conv_gemm")

extent(size, pad, dil, k, st) = (size + 2 * pad - dil * (k - 1) - 1) ÷ st + 1

share("reduction_table", "padded_matrix")

Job(work, constants::AbstractDict) = begin
    n, c, o, kw, w = (parse(Int, constants[key]) for key in ("batch", "in_channels", "out_channels", "kernel", "length"))
    kd, kh, d, h = 1, 1, 1, 1
    lo = ((kw - 1) * DILATION[3] - TRANSPOSED_PADDING[3], 0, 0)
    hi = (lo[1] + OUT_PADDING[3], 0, OUT_PADDING[1])
    xhost = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), w, h, d, c, n)
    xp = zeros(Float32, w + lo[1] + hi[1], h, d, c, n)
    xp[lo[1] + 1:lo[1] + w, :, :, :, :] = xhost
    wf = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "w.bin")))), kw, kh, kd, o, c)
    wmat = reshape(permutedims(reverse(wf; dims=(1, 2, 3)), (1, 2, 3, 5, 4)), kw * kh * kd * c, o)
    ow = extent(size(xp, 1), 0, DILATION[3], kw, 1)
    x = Dev(xp)
    Job(x, Dev(padded_matrix(wmat)), Dev(reduction_table(c, kd, kh, kw, size(xp, 1), size(xp, 2), size(xp, 3))), similar(x, Float32, ow, 1, 1, o, n))
end

share("write_y")