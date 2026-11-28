"""KernelBench level 1, problem 41 in Triton: 1D max pooling with kernel 8, stride 1, padding 4 and dilation 3.

The masked block of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0) laid over
the output: one program per (batch, feature) row and tile of 1024 contiguous output positions, each unrolling the
window's taps with the dilation, the taps in the padding loading -inf so they never win; int64 row offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING, DILATION = 8, 1, 4, 3
BLOCK = 1024


@triton.jit
def max_pool1d_kernel(
    y_ptr,
    x_ptr,
    length,
    out_length,
    KERNEL: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    DILATION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    o = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = o < out_length
    start = o * STRIDE - PADDING
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    for k in tl.static_range(KERNEL):
        pos = start + k * DILATION
        mask = inside & (pos >= 0) & (pos < length)
        best = tl.maximum(best, tl.load(x_ptr + row * length + pos, mask=mask, other=float("-inf")))
    tl.store(y_ptr + row * out_length + o, best, mask=inside)


def max_pool1d(x: torch.Tensor) -> torch.Tensor:
    batch, features, length = x.shape
    out_length = (length + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE + 1
    y = x.new_empty(batch, features, out_length)
    block = min(triton.next_power_of_2(out_length), BLOCK)
    max_pool1d_kernel[(batch * features, triton.cdiv(out_length, block))](
        y, x, length, out_length, KERNEL, STRIDE, PADDING, DILATION, BLOCK=block
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(max_pool1d)(hold(x, "cuda"))))
