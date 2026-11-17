"""KernelBench level 1, problem 26 in Triton: the exact GELU, x * Phi(x) with erf.
One element per lane and 1024 lanes per program, the elementwise kernel of the
Triton vector-add tutorial with the erf body."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup

BLOCK = 1024


@triton.jit
def gelu_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(y_ptr + offsets, 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476)), mask=mask)


def gelu(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    gelu_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(gelu)(torch.as_tensor(x, device="cuda")).cpu().numpy())
