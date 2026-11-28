"""KernelBench level 1, problem 43 in Triton: 3D max pooling with a cubic kernel 3, stride 2, padding 1 and dilation 3.

The masked block of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0) laid over
the output: one program per output row (a depth and height of a (batch, channel) volume) and tile of up to 1024
contiguous output columns, each unrolling the window's three axes with the dilation, the taps in the padding loading
-inf so they never win; int64 offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING, DILATION = 3, 2, 1, 3
BLOCK = 1024


@triton.jit
def max_pool3d_kernel(
    y_ptr,
    x_ptr,
    depth,
    height,
    width,
    out_d,
    out_h,
    out_w,
    KERNEL: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    DILATION: tl.constexpr,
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
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    for kd in tl.static_range(KERNEL):
        i = d * STRIDE - PADDING + kd * DILATION
        for kh in tl.static_range(KERNEL):
            j = h * STRIDE - PADDING + kh * DILATION
            row_inside = inside & (i >= 0) & (i < depth) & (j >= 0) & (j < height)
            for kw in tl.static_range(KERNEL):
                k = start + kw * DILATION
                mask = row_inside & (k >= 0) & (k < width)
                best = tl.maximum(best, tl.load(base + (i * height + j) * width + k, mask=mask, other=float("-inf")))
    tl.store(y_ptr + row * out_w + w, best, mask=inside)


def max_pool3d(x: torch.Tensor) -> torch.Tensor:
    batch, channels, depth, height, width = x.shape
    out_d, out_h, out_w = (
        (size + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE + 1 for size in (depth, height, width)
    )
    y = x.new_empty(batch, channels, out_d, out_h, out_w)
    block = min(triton.next_power_of_2(out_w), BLOCK)
    max_pool3d_kernel[(batch * channels * out_d * out_h, triton.cdiv(out_w, block))](
        y, x, depth, height, width, out_d, out_h, out_w, KERNEL, STRIDE, PADDING, DILATION, BLOCK=block
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(max_pool3d)(hold(x, "cuda"))))
