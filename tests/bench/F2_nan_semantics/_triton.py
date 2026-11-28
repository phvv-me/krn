"""Correctness folder F2 in Triton: every float16 pattern widened with `.to(tl.float32)`, and its absolute value
(`tl.abs`) and negation in float16. One pattern per lane and 1024 lanes per program, the elementwise kernel of the
Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0); each lane writes its row of three
columns."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def patterns_kernel(out_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    row = out_ptr + offsets * 3
    tl.store(row, x.to(tl.float32), mask=mask)
    tl.store(row + 1, tl.abs(x).to(tl.float32), mask=mask)
    tl.store(row + 2, (-x).to(tl.float32), mask=mask)


def patterns(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    out = torch.empty((n, 3), dtype=torch.float32, device=x.device)
    patterns_kernel[(triton.cdiv(n, BLOCK),)](out, x, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(patterns)(hold(codes.view(np.float16), "cuda"))))
