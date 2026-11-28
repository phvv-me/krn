# KernelBench level 1, problem 85 in Julia: a depthwise 2D convolution of a non-square plane with an asymmetric 3 by 7 kernel, stride 1, padding 0, one group per channel.
# Each threadgroup takes one output plane and a 32 by 32 tile of it: the input tile with its halo is staged once in threadgroup memory, the kernel's
# taps are held in registers, and each of 16 by 16 threads computes a 2 by 2 block of outputs. Channels-first C-order input is Julia's (W, H, 1, C, N).

share("backend", "device_shared")

const TILE = 16
const OUT = 2 * TILE
const KERNEL = (3, 7)
const PADDING = (0, 0)
const SPAN = (OUT + KERNEL[1] - 1, OUT + KERNEL[2] - 1)

share("depthwise", "write_y")