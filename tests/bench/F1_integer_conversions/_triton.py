"""Correctness folder F1 (integers) in Triton: each 16-bit pattern, held as int16, narrowed with `.to(tl.int8)` (the low
eight bits) and converted with `.to(tl.float16)` (round to nearest, ties to even). One pattern per lane and 1024 lanes
per program, the elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision
v3.9.0); each lane writes its row of two columns."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def convert_kernel(out_ptr, codes_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    codes = tl.load(codes_ptr + offsets, mask=mask)
    row = out_ptr + offsets * 2
    tl.store(row, codes.to(tl.int8).to(tl.float32), mask=mask)
    tl.store(row + 1, codes.to(tl.float16).to(tl.float32), mask=mask)


def convert(codes: torch.Tensor) -> torch.Tensor:
    n = codes.numel()
    out = torch.empty((n, 2), dtype=torch.float32, device=codes.device)
    convert_kernel[(triton.cdiv(n, BLOCK),)](out, codes, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(convert)(hold(codes.view(np.int16), "cuda"))))
