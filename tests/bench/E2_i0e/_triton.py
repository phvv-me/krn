"""Special function folder E2 in Triton: i0e as exp(-|x|) I0(x), SciPy's definition, with libdevice's cyl_bessel_i0f and
expf, since libdevice has no scaled form; I0(50) = 2.9e20 fits float32, so neither factor overflows or underflows on the
folder's range [-50, 50]. One element per lane and 1024 lanes per program over the flat input, the elementwise kernel of
the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0) with the i0e body."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 1024


@triton.jit
def i0e_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # 2**31 elements and more fit in int64
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=1.0)
    tl.store(y_ptr + offsets, libdevice.cyl_bessel_i0(x) * libdevice.exp(-tl.abs(x)), mask=mask)


def i0e(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    i0e_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(i0e)(hold(x, "cuda"))))
