"""Correctness folder F6 in Triton: each byte's low 8, 4 and 2 bits read signed and unsigned. Triton has no sub-byte
integer type, so each width is the plain idiom that stands in for one: the low bits masked for the unsigned reading,
and shifted to the top of an int32 and arithmetically shifted back for the two's complement reading. One byte per lane
and 1024 lanes per program, the elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py,
revision v3.9.0); each lane writes its row of six columns."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def widths_kernel(out_ptr, codes_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(codes_ptr + offsets, mask=mask).to(tl.int32)
    row = out_ptr + offsets * 6
    tl.store(row, (x << 24) >> 24, mask=mask)
    tl.store(row + 1, x, mask=mask)
    tl.store(row + 2, (x << 28) >> 28, mask=mask)
    tl.store(row + 3, x & 15, mask=mask)
    tl.store(row + 4, (x << 30) >> 30, mask=mask)
    tl.store(row + 5, x & 3, mask=mask)


def widths(codes: torch.Tensor) -> torch.Tensor:
    n = codes.numel()
    out = torch.empty((n, 6), dtype=torch.int32, device=codes.device)
    widths_kernel[(triton.cdiv(n, BLOCK),)](out, codes, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(widths)(hold(codes, "cuda"))))
