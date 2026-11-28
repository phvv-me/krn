"""Special function folder E2 in Triton: gammaln as libdevice's lgammaf below 12 and Stirling's series (Abramowitz and
Stegun 6.1.41 through x^-5, next term below 2e-11 at 12) from 12 on, where lgammaf is up to 1.4 float32 spacings off
(2.1e-5 near 50 on the RTX 3090, past the folder's atol). The series keeps (x - 1/2) ln x - x to one rounding: the
product's error comes back exactly from an FMA and the difference's from Fast2Sum, so what remains is logf's error
times x and the final rounding. One element per lane and 1024 lanes per program over the flat input, the elementwise
kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0) with the gammaln body;
FMA contraction off, so the error terms stay exact."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 1024


@triton.jit
def _stirling(x):
    """ln Gamma(x) for x >= 12 by A&S 6.1.41, with (x - 1/2) ln x - x carried as a sum of two floats."""
    y = x - 0.5
    t = libdevice.log(x)
    p = y * t
    p_err = tl.fma(y, t, -p)
    s = p - x
    s_err = (p - s) - x  # Fast2Sum, since p > x from 12 on
    r = 1.0 / x
    r2 = r * r
    series = r * (1.0 / 12 - r2 * (1.0 / 360 - r2 / 1260))
    return s + (s_err + p_err + (0.9189385332046727 + series))


@triton.jit
def gammaln_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # 2**31 elements and more fit in int64
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=1.0)
    tl.store(y_ptr + offsets, tl.where(x >= 12.0, _stirling(x), libdevice.lgamma(x)), mask=mask)


def gammaln(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    gammaln_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK, enable_fp_fusion=False)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(gammaln)(hold(x, "cuda"))))
