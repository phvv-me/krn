"""Correctness folder N2 (directed arithmetic) in Triton: float32 add and multiply of every pair rounded toward minus
infinity, plus infinity and zero by libdevice's directed forms (`add_rd`, `add_ru`, `add_rz`, `mul_rd`, `mul_ru`,
`mul_rz`, which are PTX's `add.rm.f32` and kin). One pair per lane and 1024 lanes per program, the elementwise kernel
of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0); each lane writes its row of six
columns."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 1024


@triton.jit
def directed_kernel(out_ptr, a_ptr, b_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    row = out_ptr + offsets * 6
    tl.store(row, libdevice.add_rd(a, b), mask=mask)
    tl.store(row + 1, libdevice.add_ru(a, b), mask=mask)
    tl.store(row + 2, libdevice.add_rz(a, b), mask=mask)
    tl.store(row + 3, libdevice.mul_rd(a, b), mask=mask)
    tl.store(row + 4, libdevice.mul_ru(a, b), mask=mask)
    tl.store(row + 5, libdevice.mul_rz(a, b), mask=mask)


def directed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = a.numel()
    out = torch.empty((n, 6), dtype=torch.float32, device=a.device)
    directed_kernel[(triton.cdiv(n, BLOCK),)](out, a, b, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    a, b = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(directed)(a, b)))
