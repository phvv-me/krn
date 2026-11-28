"""Correctness folder F3 in Triton: every float16 pattern widened to float32 (exact), then libdevice's `copysign(1, x)`
and `signbit(x)`, x == 0 and the NaN test x != x. The sign of a NaN is unspecified (numerics.md), so a NaN row's sign
columns are NaN, set in the kernel from its own NaN test. One pattern per lane and 1024 lanes per program, the
elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0)."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 1024


@triton.jit
def signs_kernel(out_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    v = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    nan = v != v
    row = out_ptr + offsets * 4
    tl.store(row, tl.where(nan, float("nan"), libdevice.copysign(tl.full(v.shape, 1.0, tl.float32), v)), mask=mask)
    tl.store(row + 1, tl.where(nan, float("nan"), (libdevice.signbit(v) != 0).to(tl.float32)), mask=mask)
    tl.store(row + 2, (v == 0).to(tl.float32), mask=mask)
    tl.store(row + 3, nan.to(tl.float32), mask=mask)


def signs(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    out = torch.empty((n, 4), dtype=torch.float32, device=x.device)
    signs_kernel[(triton.cdiv(n, BLOCK),)](out, x, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(signs)(hold(codes.view(np.float16), "cuda"))))
