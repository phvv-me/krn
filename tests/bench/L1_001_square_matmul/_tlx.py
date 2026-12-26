"""KernelBench level 1, problem 1 in TLX: the square product C = A @ B. Halves take the shared warp-specialized product,
whose sums stay in tensor memory. The other types take this folder's Triton version, compiled by TLX."""

import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy
from tlx_matmul_kernel import product

from ._triton import matmul


def square(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The product of two matrices of one shape (n, n), of their shape and dtype."""
    return (product if a.dtype in (torch.float16, torch.bfloat16) else matmul)(a, b)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(square)(a, b)))
