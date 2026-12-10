"""KernelBench level 1, problem 88 in Triton with autotuning: MinGPT's tanh GELU, one element per lane, the
elementwise kernel of the Triton vector-add tutorial with the tanh body, tanh written through exp. The block size
and warp count are tuned: the first call picks the best of 12 configs per element count, outside the timed call. A
half input is computed in float32, since tl.exp takes no half type, and stored back in its own type."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w) for b in (256, 512, 1024, 2048) for w in (2, 4, 8)]


@triton.autotune(configs=CONFIGS, key=["n_elements"])
@triton.jit
def new_gelu_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    z = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    t = 1.0 - 2.0 / (tl.exp(2.0 * z) + 1.0)
    tl.store(y_ptr + offsets, 0.5 * x * (1.0 + t), mask=mask)


def new_gelu(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    new_gelu_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](y, x, n)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(new_gelu)(hold(x, "cuda"))))
