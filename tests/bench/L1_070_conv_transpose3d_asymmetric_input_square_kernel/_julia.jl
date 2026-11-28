# KernelBench level 1, problem 70 in Julia: a 3D transposed convolution, stride 1, padding 0, output padding 0, one group, with a cubic 3 by 3 by 3 kernel.
# Job zero-pads the input by (kernel - 1) * dilation and flips the kernel, so the transposed convolution is a forward convolution with no bounds test,
# as an implicit GEMM of voxels by output channels over (input channel, kernel depth, kernel row, kernel column). Four simdgroups compute a 64 by 64
# block with weights from device memory. Channels-first C-order input is Julia's (W, H, D, C, N). Stride 1, padding 0, dilation 1, from the folder's _torch.py.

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

share("reduction_table", "padded_matrix", "job_conv_transpose3d", "write_y")