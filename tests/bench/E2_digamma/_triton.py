"""Special function folder E2 in Triton: digamma written here, since libdevice has none: the recurrence
psi(x) = psi(x + 1) - 1/x (Abramowitz and Stegun 6.3.5) lifts x past 6, where the asymptotic series of A&S 6.3.18
through x^-10 is within 1e-11; valid for x > 0, the folder's range. One element per lane and 1024 lanes per program
over the flat input, the elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py,
revision v3.9.0) with the digamma body."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def _digamma(x):
    """psi(x) for x > 0: A&S 6.3.5 lifts x past 6, where A&S 6.3.18 through x^-10 is within 1e-11."""
    shift = tl.zeros_like(x)
    for _ in tl.static_range(6):
        low = x < 6.0
        shift += tl.where(low, 1.0 / x, 0.0)
        x = tl.where(low, x + 1.0, x)
    r = 1.0 / (x * x)
    series = r * (1.0 / 12 - r * (1.0 / 120 - r * (1.0 / 252 - r * (1.0 / 240 - r / 132))))
    return tl.log(x) - 0.5 / x - series - shift


@triton.jit
def digamma_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # 2**31 elements and more fit in int64
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=1.0)
    tl.store(y_ptr + offsets, _digamma(x), mask=mask)


def digamma(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    digamma_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(digamma)(hold(x, "cuda"))))
