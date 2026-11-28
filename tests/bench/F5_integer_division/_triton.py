"""Correctness folder F5 (division) in Triton: Python's floor quotient and remainder of every int8 pair. Triton's `//`
and `%` on integers truncate toward zero (C semantics), so the floor pair is the truncated pair stepped down by one
divisor where the remainder is nonzero and its sign differs from the divisor's. A refused pair (a zero divisor, or the
signed minimum over -1) is divided by one so no lane faults, and its row is NaN, as in common.py. One pair per lane and
1024 lanes per program, the elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py,
revision v3.9.0)."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def divide_kernel(out_ptr, a_ptr, b_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask).to(tl.int32)
    b = tl.load(b_ptr + offsets, mask=mask, other=1).to(tl.int32)
    refused = (b == 0) | ((a == -128) & (b == -1))
    divisor = tl.where(refused, 1, b)
    quotient = a // divisor
    remainder = a % divisor
    step = (remainder != 0) & ((remainder < 0) != (divisor < 0))
    quotient = tl.where(step, quotient - 1, quotient)
    remainder = tl.where(step, remainder + divisor, remainder)
    row = out_ptr + offsets * 2
    tl.store(row, tl.where(refused, float("nan"), quotient.to(tl.float32)), mask=mask)
    tl.store(row + 1, tl.where(refused, float("nan"), remainder.to(tl.float32)), mask=mask)


def divide(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = a.numel()
    out = torch.empty((n, 2), dtype=torch.float32, device=a.device)
    divide_kernel[(triton.cdiv(n, BLOCK),)](out, a, b, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a, b = (hold(np.ascontiguousarray(pairs[:, byte]).view(np.int8), "cuda") for byte in (1, 0))
    data.check(to_numpy(bench(divide)(a, b)))
