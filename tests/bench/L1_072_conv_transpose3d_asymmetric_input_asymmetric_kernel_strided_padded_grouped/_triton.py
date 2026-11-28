"""KernelBench level 1, problem 72 in Triton: a 3D transposed convolution, stride 2, padding (1, 2, 3),
output padding 1, dilation 1, 4 groups, no bias.

An implicit GEMM after Inductor's Triton templates in torch 2.15.0+cu132 (torch/_inductor/kernel/conv.py, whose
ConvTranspose2d choice is templates/triton_conv2d_bwd_input.py.jinja), carried to three dimensions: output positions by
output channels as M and N, input channels by kernel taps as K, each tile of the input gathered at the stride, padding
and dilation offsets with the edges masked, groups on the grid's third axis, and one flat loop over taps and channel
blocks as in conv3d_template. Each program owns one stride phase, the output positions of one residue modulo the
stride, so the taps that reach it step by stride / gcd(stride, dilation) from the first one and the loop visits only
those, never a tap that misses it. The product is computed transposed, out[N, M] = w[N, K] @ x[K, M], so the gathers
run along the contiguous width. float32 dots at IEEE precision; int64 offsets.

Tiles: 128 output positions by the group's output channels rounded up to a power of two within 16 to 64, by 8
input channels; 4 warps, 3 stages; no autotuning.

A stride above 1 makes the stores step by the stride along the width, and the channel tile's floor of 16 leaves rows
idle where a group has fewer output channels (half of them at L1_072 and L1_073 kb). torch 2.15 runs Inductor's
transposed template only for 2-D convolutions and never on CUDA (conv.py, disable_triton_conv_bwd), so torch.compile's
CUDA rows here are cuDNN's."""

import math

import pytest
import torch
import triton
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy
from triton_conv_transpose3d_kernel import conv_transpose3d_kernel

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 2, 2), (1, 2, 3), (1, 1, 1), (1, 1, 1), 4
BLOCK_M, BLOCK_N, BLOCK_K = 128, 64, 8


def conv_transpose3d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, in_c, *size = x.shape
    group_in_c, group_out_c, *kernel = in_c // GROUPS, *w.shape[1:]
    out = [
        (i - 1) * s - 2 * p + d * (k - 1) + op + 1
        for i, s, p, d, k, op in zip(size, STRIDE, PADDING, DILATION, kernel, OUTPUT_PADDING, strict=True)
    ]
    phase = [triton.cdiv(o, s) for o, s in zip(out, STRIDE, strict=True)]
    step = [s // math.gcd(s, d) for s, d in zip(STRIDE, DILATION, strict=True)]
    y = x.new_empty(batch, GROUPS * group_out_c, *out)
    block_n = min(BLOCK_N, max(triton.next_power_of_2(group_out_c), 16))
    grid = (
        triton.cdiv(batch * math.prod(phase), BLOCK_M),
        triton.cdiv(group_out_c, block_n),
        GROUPS * math.prod(STRIDE),
    )
    conv_transpose3d_kernel[grid](
        y,
        x,
        w,
        batch,
        *size,
        *out,
        *phase,
        *kernel,
        *STRIDE,
        *PADDING,
        *DILATION,
        *step,
        GROUPS,
        group_in_c,
        group_out_c,
        BLOCK_M=BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    x, w = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(conv_transpose3d)(x, w)))
