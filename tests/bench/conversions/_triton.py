"""Conversions in Triton with `.to`: every 16-bit pattern as float16 and as bfloat16 widened to float32, and the float16
values narrowed to bfloat16 (round to nearest, ties to even) and widened back, or held as int16, narrowed to int8 (the
low eight bits) and converted to float16. One pattern per lane and 1024 lanes per program, the elementwise kernel of the
Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0); each lane writes its row of columns."""

import ml_dtypes
import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def convert_floats_kernel(out_ptr, half_ptr, brain_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    half = tl.load(half_ptr + offsets, mask=mask)
    row = out_ptr + offsets * 3
    tl.store(row, half.to(tl.float32), mask=mask)
    tl.store(row + 1, half.to(tl.bfloat16).to(tl.float32), mask=mask)
    tl.store(row + 2, tl.load(brain_ptr + offsets, mask=mask).to(tl.float32), mask=mask)


def convert_floats(half: torch.Tensor, brain: torch.Tensor) -> torch.Tensor:
    n = half.numel()
    out = torch.empty((n, 3), dtype=torch.float32, device=half.device)
    convert_floats_kernel[(triton.cdiv(n, BLOCK),)](out, half, brain, n, BLOCK=BLOCK)
    return out


@triton.jit
def convert_integers_kernel(out_ptr, codes_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    codes = tl.load(codes_ptr + offsets, mask=mask)
    row = out_ptr + offsets * 2
    tl.store(row, codes.to(tl.int8).to(tl.float32), mask=mask)
    tl.store(row + 1, codes.to(tl.float16).to(tl.float32), mask=mask)


def convert_integers(codes: torch.Tensor) -> torch.Tensor:
    n = codes.numel()
    out = torch.empty((n, 2), dtype=torch.float32, device=codes.device)
    convert_integers_kernel[(triton.cdiv(n, BLOCK),)](out, codes, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    if data.params["kind"] == "integers":
        result = bench(convert_integers)(hold(codes.view(np.int16), "cuda"))
    else:
        half, brain = hold(codes.view(np.float16), "cuda"), hold(codes.view(ml_dtypes.bfloat16), "cuda")
        result = bench(convert_floats)(half, brain)
    data.check(to_numpy(result))
