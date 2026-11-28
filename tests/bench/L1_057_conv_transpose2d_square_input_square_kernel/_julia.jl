# KernelBench level 1, problem 57 in Julia: a 2D transposed convolution, stride 1, padding 0, output padding 0, one group. Job zero-pads the input by
# (kernel - 1) * dilation and flips the kernel, so the transposed convolution is a forward convolution with no bounds test, as an implicit GEMM of
# pixels by output channels over (input channel, kernel row, kernel column). Four simdgroups compute a 64 by 64 block with weights from device memory.
# Channels-first C-order input is Julia's (W, H, 1, C, N). Stride 1, padding 0, dilation 1, from the folder's _torch.py.

share("backend", "device_shared")

const TILE = 16
const BLOCK = 4 * TILE
const STEP = 16
const STRIDE, PADDING, DILATION = (1, 1, 1), (0, 0, 0), (1, 1, 1)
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
    n, c, o = (parse(Int, constants[key]) for key in ("batch", "in_channels", "out_channels"))
    kh, kw, h, w = (parse(Int, constants[key]) for key in ("kernel_h", "kernel_w", "height", "width"))
    kd, d = 1, 1
    lo = ((kw - 1) * DILATION[3] - TRANSPOSED_PADDING[3], (kh - 1) * DILATION[2] - TRANSPOSED_PADDING[2], 0)
    hi = (lo[1] + OUT_PADDING[3], lo[2] + OUT_PADDING[2], OUT_PADDING[1])
    xhost = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), w, h, d, c, n)
    xp = zeros(Float32, w + lo[1] + hi[1], h + lo[2] + hi[2], d, c, n)
    xp[lo[1] + 1:lo[1] + w, lo[2] + 1:lo[2] + h, :, :, :] = xhost
    wf = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "w.bin")))), kw, kh, kd, o, c)
    wmat = reshape(permutedims(reverse(wf; dims=(1, 2, 3)), (1, 2, 3, 5, 4)), kw * kh * kd * c, o)
    ow, oh = extent(size(xp, 1), 0, DILATION[3], kw, 1), extent(size(xp, 2), 0, DILATION[2], kh, 1)
    x = Dev(xp)
    Job(x, Dev(padded_matrix(wmat)), Dev(reduction_table(c, kd, kh, kw, size(xp, 1), size(xp, 2), d)), similar(x, Float32, ow, oh, 1, o, n))
end

share("write_y")