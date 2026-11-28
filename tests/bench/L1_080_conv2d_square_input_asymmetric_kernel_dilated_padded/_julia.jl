# KernelBench level 1, problem 80 in Julia: a dilated, padded 2D convolution with an asymmetric 5 by 9 kernel, as an implicit GEMM of pixels by
# output channels over (input channel, kernel row, kernel column). Four simdgroups compute a 64 by 64 block, each 16-wide step gathering the
# input tile into threadgroup memory through a table built in Job, and multiplying 8 by 8 fragments with weights from device memory.
# Channels-first C-order input is Julia's (W, H, 1, C, N). Stride 1, padding (2, 4), dilation (2, 3), from the folder's _torch.py.

share("backend", "device_shared")

const TILE = 16
const BLOCK = 4 * TILE
const STEP = 16
const STRIDE, PADDING, DILATION = (1, 1, 1), (0, 2, 4), (1, 2, 3)

share("outer_muladd")

struct Job{X,W,T,Y}
    x::X
    w::W
    tab::T
    y::Y
end

share("conv_gemm_2d")

extent(size, pad, dil, k, st) = (size + 2 * pad - dil * (k - 1) - 1) ÷ st + 1

share("reduction_table_2d", "padded_weights")

Job(work, constants::AbstractDict) = begin
    n, c, o, kh, kw, h, w = (parse(Int, constants[key]) for key in ("batch", "in_channels", "out_channels", "kernel_h", "kernel_w", "height", "width"))
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), w, h, 1, c, n))
    wt = Dev(padded_weights(joinpath(work, "in", "w.bin"), c * kh * kw, o))
    oh, ow = extent(h, PADDING[2], DILATION[2], kh, STRIDE[2]), extent(w, PADDING[3], DILATION[3], kw, STRIDE[3])
    Job(x, wt, Dev(reduction_table(c, kh, kw, w, h)), similar(x, Float32, ow, oh, 1, o, n))
end

share("write_y")