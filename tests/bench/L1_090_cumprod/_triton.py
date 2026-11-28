"""KernelBench level 1, problem 90 in Triton: the cumulative product along each row, one program per row.

L1_089's row scan, the blocked loop of the fused softmax tutorial (python/tutorials/02-fused-softmax.py, revision
v3.9.0) with the running state a product: each block of up to 1024 elements, sized to the row, is scanned by
tl.associative_scan with a multiply, scaled by the product of the earlier blocks, and its own product carried on;
int64 offsets, float32 throughout."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 1024


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def cumprod_kernel(y_ptr, x_ptr, length, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * length
    cols = tl.arange(0, BLOCK)
    carry = 1.0
    for start in range(0, length, BLOCK):
        idx = start + cols
        mask = idx < length
        x = tl.load(x_ptr + row + idx, mask=mask, other=1.0)
        tl.store(y_ptr + row + idx, tl.associative_scan(x, 0, _mul) * carry, mask=mask)
        carry *= tl.reduce(x, 0, _mul)


@cache
def _block(length: int) -> int:
    """The block of a row of `length`, worked out once per length so a call pays a lookup, not the arithmetic."""
    return min(triton.next_power_of_2(length), BLOCK)


def cumprod_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    cumprod_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=_block(x.shape[1]))
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(cumprod_rows)(hold(x, "cuda"))))
