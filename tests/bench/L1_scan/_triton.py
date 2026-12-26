"""KernelBench level 1, the scans along rows in Triton, one kernel a scan.

The row program of the Triton fused-softmax tutorial (python/tutorials/02-fused-softmax.py, revision v3.9.0) with
`tl.cumsum` or `tl.cumprod` over the row's tiles and the carry of the tiles before. The int32 vector is one row of
4096-element blocks with eight warps, whose adds wrap as two's complement, the inclusive sum and the exclusive one (the
inclusive less the element) written side by side."""

from functools import cache, partial

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

from tests.bench.L1_scan.common import mixed

BLOCK = 1024
WIDE = 4096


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


@triton.jit
def wrapped_kernel(y_ptr, x_ptr, length, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    carry = tl.zeros([], dtype=tl.int32)
    for start in range(0, length, BLOCK):
        idx = start + cols
        mask = idx < length
        x = tl.load(x_ptr + idx, mask=mask, other=0)
        inclusive = tl.cumsum(x, 0) + carry
        tl.store(y_ptr + 2 * idx, inclusive, mask=mask)
        tl.store(y_ptr + 2 * idx + 1, inclusive - x, mask=mask)
        carry += tl.sum(x, 0)


def wrapped_cumsums(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty((x.shape[0], 2), device=x.device, dtype=torch.int32)
    wrapped_kernel[(1,)](y, x, x.shape[0], BLOCK=WIDE, num_warps=8)
    return y


@cache
def _block(length: int) -> int:
    """The block of a row of `length`, worked out once per length so a call pays a lookup, not the arithmetic."""
    return min(triton.next_power_of_2(length), BLOCK)


def scanned(kernel, x: torch.Tensor, *mask: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    kernel[(x.shape[0],)](y, x, *mask, x.shape[1], BLOCK=_block(x.shape[1]))
    return y


SCANS = {
    "cumprod": partial(scanned, cumprod_kernel),
    "reverse": partial(scanned, cumsum_reverse_kernel),
    "exclusive": partial(scanned, cumsum_exclusive_kernel),
    "masked": partial(scanned, masked_cumsum_kernel),
    "wrapped": wrapped_cumsums,
}


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    scan = data.params["scan"]
    inputs = [mixed(*data.inputs)] if scan == "wrapped" else data.inputs
    data.check(to_numpy(bench(SCANS[scan])(*(hold(v, "cuda") for v in inputs))).astype(np.float64))
