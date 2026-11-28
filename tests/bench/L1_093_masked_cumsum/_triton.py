"""KernelBench level 1, problem 93 in Triton: the cumulative sum of the kept elements along each row, one program per
row.

L1_089's row scan, the blocked loop of the fused softmax tutorial (python/tutorials/02-fused-softmax.py, revision
v3.9.0), with the mask applied in the load: an element whose mask draw is at least one half is kept, any other reads
zero; each block of up to 1024 elements, sized to the row, is scanned with tl.cumsum, the block total carried on; int64
offsets, float32 throughout."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 1024


@triton.jit
def masked_cumsum_kernel(y_ptr, x_ptr, mask_ptr, length, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * length
    cols = tl.arange(0, BLOCK)
    carry = 0.0
    for start in range(0, length, BLOCK):
        idx = start + cols
        inside = idx < length
        keep = tl.load(mask_ptr + row + idx, mask=inside, other=0.0) >= 0.5
        x = tl.load(x_ptr + row + idx, mask=inside & keep, other=0.0)
        tl.store(y_ptr + row + idx, tl.cumsum(x, 0) + carry, mask=inside)
        carry += tl.sum(x, 0)


@cache
def _block(length: int) -> int:
    """The block of a row of `length`, worked out once per length so a call pays a lookup, not the arithmetic."""
    return min(triton.next_power_of_2(length), BLOCK)


def masked_cumsum(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    masked_cumsum_kernel[(x.shape[0],)](y, x, mask, x.shape[1], BLOCK=_block(x.shape[1]))
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    x, mask = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(masked_cumsum)(x, mask)))
