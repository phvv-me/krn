"""KernelBench level 1, problem 46 in Triton: 3D average pooling with a cubic kernel 3, stride 2 and padding 1, the
padding counted as zeros (count_include_pad), so every window divides by 27.

The masked block of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0) laid over
the output: one program per output row (a depth and height of a (batch, channel) volume) and tile of up to 1024
contiguous output columns, each unrolling the window's three axes in order into a float32 sum, the taps in the padding
loading zero, then one correctly rounded division by the window; int64 offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING = 3, 2, 1
BLOCK = 1024


@triton.jit
def avg_pool3d_kernel(
    y_ptr,
    x_ptr,
    depth,
    height,
    width,
    out_d,
    out_h,
    out_w,
    window,
    KERNEL: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = row % out_h
    d = row // out_h % out_d
    volume = row // (out_h * out_d)
    w = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = w < out_w
    start = w * STRIDE - PADDING
    base = x_ptr + volume * depth * height * width
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for kd in tl.static_range(KERNEL):
        i = d * STRIDE - PADDING + kd
        for kh in tl.static_range(KERNEL):
            j = h * STRIDE - PADDING + kh
            row_inside = inside & (i >= 0) & (i < depth) & (j >= 0) & (j < height)
            for kw in tl.static_range(KERNEL):
                k = start + kw
                total += tl.load(
                    base + (i * height + j) * width + k, mask=row_inside & (k >= 0) & (k < width), other=0.0
                )
    tl.store(y_ptr + row * out_w + w, tl.div_rn(total, window), mask=inside)


def avg_pool3d(x: torch.Tensor) -> torch.Tensor:
    batch, channels, depth, height, width = x.shape
    out_d, out_h, out_w = ((size + 2 * PADDING - KERNEL) // STRIDE + 1 for size in (depth, height, width))
    y = x.new_empty(batch, channels, out_d, out_h, out_w)
    block = min(triton.next_power_of_2(out_w), BLOCK)
    avg_pool3d_kernel[(batch * channels * out_d * out_h, triton.cdiv(out_w, block))](
        y, x, depth, height, width, out_d, out_h, out_w, float(KERNEL**3), KERNEL, STRIDE, PADDING, BLOCK=block
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(avg_pool3d)(hold(x, "cuda"))))
