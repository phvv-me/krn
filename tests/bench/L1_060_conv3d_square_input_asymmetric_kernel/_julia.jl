# KernelBench level 1, problem 60 in Julia: a 3D convolution of a cubic volume with an asymmetric 3 by 5 by 7 kernel, as an implicit GEMM of
# voxels by output channels over (input channel, kernel depth, kernel row, kernel column). Four simdgroups compute a 64 by 64 block, each 16-wide
# step gathering the input tile into threadgroup memory through a table built in Job, and multiplying 8 by 8 fragments with weights from device
# memory. Channels-first C-order input is Julia's (W, H, D, C, N). Stride 1, padding 0, dilation 1, from the folder's _torch.py.

share("backend", "device_shared")

const TILE = 16
const BLOCK = 4 * TILE
const STEP = 16
const STRIDE, PADDING, DILATION = (1, 1, 1), (0, 0, 0), (1, 1, 1)

share("outer_muladd")

struct Job{X,W,T,Y}
    x::X
    w::W
    tab::T
    y::Y
end

share("gather_volume", "conv_gemm")

extent(size, pad, dil, k, st) = (size + 2 * pad - dil * (k - 1) - 1) ÷ st + 1

share("reduction_table", "padded_weights", "job_conv3d", "write_y")