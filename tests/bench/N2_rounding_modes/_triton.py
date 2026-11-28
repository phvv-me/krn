"""Correctness folder N2 in Triton: every float16 pattern widened to float32, then libdevice's `floor`, `ceil`, `trunc`,
`rint` (to nearest, ties to even) and `round` (to nearest, ties away from zero), which are PTX's `cvt.rmi`, `cvt.rpi`,
`cvt.rzi` and `cvt.rni` and libdevice's half-away rounding. One pattern per lane and 1024 lanes per program, the
elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0); each lane
writes its row of five columns."""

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
def rounded_kernel(out_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    v = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    row = out_ptr + offsets * 5
    tl.store(row, libdevice.floor(v), mask=mask)
    tl.store(row + 1, libdevice.ceil(v), mask=mask)
    tl.store(row + 2, libdevice.trunc(v), mask=mask)
    tl.store(row + 3, libdevice.rint(v), mask=mask)
    tl.store(row + 4, libdevice.round(v), mask=mask)


def rounded(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    out = torch.empty((n, 5), dtype=torch.float32, device=x.device)
    rounded_kernel[(triton.cdiv(n, BLOCK),)](out, x, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(rounded)(hold(codes.view(np.float16), "cuda"))))
