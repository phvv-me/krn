"""KernelBench level 1, problem 26 in Triton with autotuning: the exact GELU, x * Phi(x) with erf. The elementwise
kernel of the Triton vector-add tutorial with the erf body, one element per lane, tuned over block size and warp
count: the first call picks the best of 12 configs per element count, outside the timed call."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup

CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w) for b in (256, 512, 1024, 2048) for w in (2, 4, 8)]


@triton.autotune(configs=CONFIGS, key=["n_elements"])
@triton.jit
def gelu_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(y_ptr + offsets, 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476)), mask=mask)


def gelu(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    gelu_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](y, x, n)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(gelu)(torch.as_tensor(x, device="cuda")).cpu().numpy())
