"""KernelBench level 1, problem 45 in Triton: 2D average pooling with a square kernel 11, stride 11 and no padding.

The masked block of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0) laid over
the output: one program per output row of a (batch, channel) plane and tile of up to 1024 contiguous output columns,
each unrolling the window's rows and columns in order into a float32 sum, then one correctly rounded division by the
window (count_include_pad, so always 121); int64 plane offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING = 11, 11, 0
BLOCK = 1024


@triton.jit
def avg_pool2d_kernel(
    y_ptr,
    x_ptr,
    height,
    width,
    out_h,
    out_w,
    window,
    KERNEL: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    plane, h = row // out_h, row % out_h
    w = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = w < out_w
    start = w * STRIDE - PADDING
    base = x_ptr + plane * height * width
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for kh in tl.static_range(KERNEL):
        i = h * STRIDE - PADDING + kh
        row_inside = inside & (i >= 0) & (i < height)
        for kw in tl.static_range(KERNEL):
            j = start + kw
            total += tl.load(base + i * width + j, mask=row_inside & (j >= 0) & (j < width), other=0.0)
    tl.store(y_ptr + row * out_w + w, tl.div_rn(total, window), mask=inside)


def avg_pool2d(x: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    out_h, out_w = ((size + 2 * PADDING - KERNEL) // STRIDE + 1 for size in (height, width))
    y = x.new_empty(batch, channels, out_h, out_w)
    block = min(triton.next_power_of_2(out_w), BLOCK)
    avg_pool2d_kernel[(batch * channels * out_h, triton.cdiv(out_w, block))](
        y, x, height, width, out_h, out_w, float(KERNEL * KERNEL), KERNEL, STRIDE, PADDING, BLOCK=block
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(avg_pool2d)(hold(x, "cuda"))))
