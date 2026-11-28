"""Special function folder E2 in Triton: erfinv as libdevice's erfinvf. One element per lane and 1024 lanes per program
over the flat input, the elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py,
revision v3.9.0) with the erfinv body."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 1024


@triton.jit
def erfinv_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # 2**31 elements and more fit in int64
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=1.0)
    tl.store(y_ptr + offsets, libdevice.erfinv(x), mask=mask)


def erfinv(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    erfinv_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(erfinv)(hold(x, "cuda"))))
