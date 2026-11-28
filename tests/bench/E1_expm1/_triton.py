"""Elementary function folder E1 in Triton: expm1, one element per lane and 1024 lanes per program, the elementwise
kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0); the body is libdevice's
expm1f, since tl has no expm1; float32 throughout."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 1024


@triton.jit
def expm1_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # 2**31 elements and more fit in int64
    mask = offsets < n_elements
    tl.store(y_ptr + offsets, libdevice.expm1(tl.load(x_ptr + offsets, mask=mask)), mask=mask)


def expm1(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    expm1_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(expm1)(hold(x, "cuda"))))
