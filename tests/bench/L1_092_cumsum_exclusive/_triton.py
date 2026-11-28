"""KernelBench level 1, problem 92 in Triton: the exclusive cumulative sum along each row, one program per row.

L1_089's row scan, the blocked loop of the fused softmax tutorial (python/tutorials/02-fused-softmax.py, revision
v3.9.0), shifted by one: each block of up to 1024 elements, sized to the row, writes the sum of the earlier blocks
plus its inclusive tl.cumsum less its own element, and carries its total on; int64 offsets, float32 throughout."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 1024


@triton.jit
def cumsum_exclusive_kernel(y_ptr, x_ptr, length, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * length
    cols = tl.arange(0, BLOCK)
    carry = 0.0
    for start in range(0, length, BLOCK):
        idx = start + cols
        mask = idx < length
        x = tl.load(x_ptr + row + idx, mask=mask, other=0.0)
        tl.store(y_ptr + row + idx, carry + (tl.cumsum(x, 0) - x), mask=mask)
        carry += tl.sum(x, 0)


@cache
def _block(length: int) -> int:
    """The block of a row of `length`, worked out once per length so a call pays a lookup, not the arithmetic."""
    return min(triton.next_power_of_2(length), BLOCK)


def cumsum_exclusive(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    cumsum_exclusive_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=_block(x.shape[1]))
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(cumsum_exclusive)(hold(x, "cuda"))))
