"""KernelBench level 1, problem 44 in Triton: 1D average pooling with kernel 8, stride 1 and padding 4, the padding
counted as zeros (count_include_pad), so every window divides by 8.

The masked block of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0) laid over
the output: one program per (batch, channel) row and tile of 1024 contiguous output positions, each unrolling the
window's taps in order into a float32 sum, the taps in the padding loading zero, then one correctly rounded division
by the window; int64 row offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING = 8, 1, 4
BLOCK = 1024


@triton.jit
def avg_pool1d_kernel(
    y_ptr,
    x_ptr,
    length,
    out_length,
    window,
    KERNEL: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    o = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = o < out_length
    start = o * STRIDE - PADDING
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(KERNEL):
        pos = start + k
        total += tl.load(x_ptr + row * length + pos, mask=inside & (pos >= 0) & (pos < length), other=0.0)
    tl.store(y_ptr + row * out_length + o, tl.div_rn(total, window), mask=inside)


def avg_pool1d(x: torch.Tensor) -> torch.Tensor:
    batch, channels, length = x.shape
    out_length = (length + 2 * PADDING - KERNEL) // STRIDE + 1
    y = x.new_empty(batch, channels, out_length)
    block = min(triton.next_power_of_2(out_length), BLOCK)
    avg_pool1d_kernel[(batch * channels, triton.cdiv(out_length, block))](
        y, x, length, out_length, float(KERNEL), KERNEL, STRIDE, PADDING, BLOCK=block
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(avg_pool1d)(hold(x, "cuda"))))
