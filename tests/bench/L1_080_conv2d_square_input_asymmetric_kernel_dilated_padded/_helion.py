"""KernelBench level 1, problem 80 in Helion: 2D convolution, kernel 5 x 9, stride 1, padding (2, 4), dilation (2, 3).

Implicit GEMM after Inductor's convolution2d template (torch/_inductor/kernel/conv.py, torch 2.15.0+cu132) in the tile
form of Helion's examples/matmul.py (revision bfa02d4f): hl.tile over the images, the groups, the output channels and
the output positions, each tile of channels times positions a GEMM whose K is the flat (input channel, kernel row,
kernel column) index, the weights' own row layout. Each A tile is an hl.load gathered from the flat input at the
strided, padded and dilated positions, out-of-image taps masked to zero, never an im2col buffer, and torch.addmm takes
it with the weights' tile at IEEE precision, channels by positions so the gathers and the stores run along contiguous
columns. A fixed Config of 64 channels by 256 positions by 8 of K (at small, with 4 output channels, most of a
tile is masked; those rows are launch-bound), 4 warps, 3 stages; FMA contraction off; Helion picks
int64 indices where the output passes 2**31 entries."""

import pytest
import torch
from helion_conv2d_kernel import conv2d_kernel
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, DILATION, GROUPS = (1, 1), (2, 4), (2, 3), 1


def conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, _, *in_hw = x.shape
    out_c, _, *kernel = w.shape
    out_hw = [
        (size + 2 * pad - dil * (k - 1) - 1) // st + 1
        for size, pad, dil, k, st in zip(in_hw, PADDING, DILATION, kernel, STRIDE, strict=True)
    ]
    y = torch.empty((batch, GROUPS, out_c // GROUPS, out_hw[0] * out_hw[1]), device=x.device, dtype=x.dtype)
    conv2d_kernel(y, x, w.view(GROUPS, out_c // GROUPS, -1), out_hw[1], kernel[1], *STRIDE, *PADDING, *DILATION)
    return y.view(batch, out_c, *out_hw)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    x, w = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(conv2d)(x, w)))
