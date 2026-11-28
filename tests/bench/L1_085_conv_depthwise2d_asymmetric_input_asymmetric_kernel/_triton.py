"""KernelBench level 1, problem 85 in Triton: a depthwise 2-D convolution, one 3 by 7 filter per channel, stride 1,
padding 0, dilation 1, no bias.

A direct stencil, not a GEMM: there is no sum over channels, so the work is bandwidth-bound. The masked block of the
Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision 58c0b9ae) laid over the output as a 2-D tile:
one program per (batch, channel) plane and tile of 2 output rows by up to 512 columns (256 here, a whole row; the
fastest of 8 shapes from 2 by 512 to 64 by 64 on the RTX 5080), the kernel's taps unrolled with tl.static_range, each a
masked load of the input shifted by its tap times the channel's scalar weight; the taps of a tile overlap, so its input
and halo come from DRAM once and the shifted reads hit L1. int64 plane offsets, float32 throughout."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, DILATION = 1, 0, 1
BLOCK_H, BLOCK_W = 2, 512


@triton.jit
def depthwise_conv2d_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    channels,
    height,
    width,
    out_h,
    out_w,
    KERNEL_H: tl.constexpr,
    KERNEL_W: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    DILATION: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    plane = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    cols = tl.program_id(2) * BLOCK_W + tl.arange(0, BLOCK_W)
    base = x_ptr + plane * height * width
    taps = w_ptr + (plane % channels) * KERNEL_H * KERNEL_W
    acc = tl.zeros([BLOCK_H, BLOCK_W], dtype=tl.float32)
    for u in tl.static_range(KERNEL_H):
        i = rows * STRIDE - PADDING + u * DILATION
        row_inside = (i >= 0) & (i < height)
        for v in tl.static_range(KERNEL_W):
            j = cols * STRIDE - PADDING + v * DILATION
            mask = row_inside[:, None] & ((j >= 0) & (j < width))[None, :]
            tap = tl.load(base + i[:, None] * width + j[None, :], mask=mask, other=0.0)
            acc += tap * tl.load(taps + u * KERNEL_W + v)
    inside = (rows < out_h)[:, None] & (cols < out_w)[None, :]
    tl.store(y_ptr + plane * out_h * out_w + rows[:, None] * out_w + cols[None, :], acc, mask=inside)


def depthwise_conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    kernel_h, kernel_w = w.shape[2:]
    out_h = (height + 2 * PADDING - DILATION * (kernel_h - 1) - 1) // STRIDE + 1
    out_w = (width + 2 * PADDING - DILATION * (kernel_w - 1) - 1) // STRIDE + 1
    y = x.new_empty(batch, channels, out_h, out_w)
    block_w = min(triton.next_power_of_2(out_w), BLOCK_W)
    grid = (batch * channels, triton.cdiv(out_h, BLOCK_H), triton.cdiv(out_w, block_w))
    depthwise_conv2d_kernel[grid](
        y, x, w, channels, height, width, out_h, out_w, kernel_h, kernel_w, STRIDE, PADDING, DILATION, BLOCK_H, block_w
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    x, w = data.inputs
    data.check(to_numpy(bench(depthwise_conv2d)(hold(x, "cuda"), hold(w, "cuda"))))
