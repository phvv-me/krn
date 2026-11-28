"""KernelBench level 1, problem 91 in Triton: the reverse cumulative sum along each row, one program per row.

L1_089's row scan, the blocked loop of the fused softmax tutorial (python/tutorials/02-fused-softmax.py, revision
v3.9.0), walked from the end of the row: each block of up to 1024 elements, sized to the row, is scanned from its last
element with tl.cumsum(reverse=True), the sum of the later blocks is added, and the block total carried on to the block
before it; int64 offsets, float32 throughout."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 1024


@triton.jit
def cumsum_reverse_kernel(y_ptr, x_ptr, length, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * length
    cols = tl.arange(0, BLOCK)
    carry = 0.0
    for end in range(length, 0, -BLOCK):
        idx = end - BLOCK + cols
        mask = idx >= 0
        x = tl.load(x_ptr + row + idx, mask=mask, other=0.0)
        tl.store(y_ptr + row + idx, tl.cumsum(x, 0, reverse=True) + carry, mask=mask)
        carry += tl.sum(x, 0)


@cache
def _block(length: int) -> int:
    """The block of a row of `length`, worked out once per length so a call pays a lookup, not the arithmetic."""
    return min(triton.next_power_of_2(length), BLOCK)


def cumsum_reverse(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    cumsum_reverse_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=_block(x.shape[1]))
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(cumsum_reverse)(hold(x, "cuda"))))
