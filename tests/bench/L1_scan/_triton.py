"""KernelBench level 1, the scans along rows in Triton, one kernel a scan.

The row program of the Triton fused-softmax tutorial (python/tutorials/02-fused-softmax.py, revision v3.9.0) with
`tl.cumsum` or `tl.cumprod` over the row's tiles and the carry of the tiles before."""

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


def cumsum_reverse(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    cumsum_reverse_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=_block(x.shape[1]))
    return y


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


def cumsum_exclusive(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    cumsum_exclusive_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=_block(x.shape[1]))
    return y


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


def masked_cumsum(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    masked_cumsum_kernel[(x.shape[0],)](y, x, mask, x.shape[1], BLOCK=_block(x.shape[1]))
    return y


VERSIONS = {
    "L1_090_cumprod": cumprod_rows,
    "L1_091_cumsum_reverse": cumsum_reverse,
    "L1_092_cumsum_exclusive": cumsum_exclusive,
    "L1_093_masked_cumsum": masked_cumsum,
}


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    data.check(to_numpy(bench(VERSIONS[data.problem])(*(hold(v, "cuda") for v in data.inputs))))
