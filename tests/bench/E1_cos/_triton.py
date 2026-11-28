"""Elementary function folder E1 in Triton: cos, one element per lane and 1024 lanes per program, the elementwise kernel
of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0); the body is tl.cos, which
lowers to libdevice's accurate cosf; float32 throughout."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def cos_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # 2**31 elements and more fit in int64
    mask = offsets < n_elements
    tl.store(y_ptr + offsets, tl.cos(tl.load(x_ptr + offsets, mask=mask)), mask=mask)


def cos(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    cos_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(cos)(hold(x, "cuda"))))
