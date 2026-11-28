"""Correctness folder F5 in Triton: each pattern's bytes as two int8 operands, and `+`, `-` and `*` on int8 values,
which wrap in two's complement. One pair per lane and 1024 lanes per program, the elementwise kernel of the Triton
vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0); each lane writes its row of three columns."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def wrap_kernel(out_ptr, a_ptr, b_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    row = out_ptr + offsets * 3
    tl.store(row, a + b, mask=mask)
    tl.store(row + 1, a - b, mask=mask)
    tl.store(row + 2, a * b, mask=mask)


def wrap_ops(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = a.numel()
    out = torch.empty((n, 3), dtype=torch.int8, device=a.device)
    wrap_kernel[(triton.cdiv(n, BLOCK),)](out, a, b, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a, b = (hold(np.ascontiguousarray(pairs[:, byte]).view(np.int8), "cuda") for byte in (1, 0))
    data.check(to_numpy(bench(wrap_ops)(a, b)))
