"""Correctness folder U1 in Triton: the first invalid byte, validity and code-point count of every two-byte row, one row
per lane and 1024 lanes per program, the flat grid of the vector-add tutorial (python/tutorials/01-vector-add.py,
revision v3.9.0). Triton has no string decoder, so the closed form of Unicode's well-formed byte table (The Unicode
Standard 16.0, Table 3-7) stands in for krn.data.strings, as in the torch version."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def utf8_kernel(out_ptr, codes_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    code = tl.load(codes_ptr + offsets, mask=mask).to(tl.uint32)
    first, second = code >> 8, code & 0xFF
    ascii_first = first < 0x80
    lead_continuation = (first >= 0xC2) & (first <= 0xDF) & (second >= 0x80) & (second <= 0xBF)
    valid = (ascii_first & (second < 0x80)) | lead_continuation
    row = out_ptr + offsets * 3
    tl.store(row, tl.where(valid, 0xFFFFFFFF, ascii_first.to(tl.uint32)), mask=mask)
    tl.store(row + 1, valid.to(tl.uint32), mask=mask)
    tl.store(row + 2, tl.where(valid, 1 + ascii_first.to(tl.uint32), 0), mask=mask)


def utf8_rows(codes: torch.Tensor) -> torch.Tensor:
    n = codes.numel()
    out = torch.empty((n, 3), dtype=torch.uint32, device=codes.device)
    utf8_kernel[(triton.cdiv(n, BLOCK),)](out, codes, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(utf8_rows)(hold(codes, "cuda"))).astype(np.float64))
