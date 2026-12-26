"""KernelBench level 1, the products of a matrix in TLX, for the problems that are the product of two matrices, leading
axes of A flattened into rows: the shared warp-specialized product, whose sums stay in tensor memory and which loads a
transposed A as it is stored. Eight-bit operands take this folder's Triton version, compiled by TLX."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy
from tlx_matmul_kernel import product

from tests.bench.L1_matmul.common import matrix_shapes

from ._triton import matmul


def leading(a: torch.Tensor, b: torch.Tensor, transposed: bool = False) -> torch.Tensor:
    """The product (..., m, n) of `a` (..., m, k), or (k, m) when `transposed`, and `b` (k, n), of their dtype."""
    if a.dtype == torch.float8_e4m3fn:
        return matmul(a, b)
    if transposed:
        return product(a, b, flipped=True)
    left, right, out = matrix_shapes(a.shape, b.shape)
    return product(a.view(left), b.view(right)).view(out)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    if len(data.inputs) != 2 or data.inputs[0].ndim < 2 or data.inputs[1].ndim > 2:
        pytest.skip("unsupported: this version is the product of two matrices, and this problem is another product")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(partial(leading, transposed=data.params.get("transposed", False)))(a, b)))
