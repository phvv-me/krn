"""KernelBench level 1, the products of a matrix in eager PyTorch: `torch.matmul`, a broadcast for a diagonal or a
scalar, and `torch.triu` or `torch.tril` over the product, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

from tests.bench.L1_matmul.common import product_call


def product(
    a: torch.Tensor, b: torch.Tensor | None = None, triangle: str = "", diagonal: bool = False, scalar: float = 0.0
) -> torch.Tensor:
    if b is None:
        return a * scalar
    if diagonal:
        return a.unsqueeze(1) * b
    out = torch.matmul(a, b)
    if b.ndim == 1:
        return out.unsqueeze(1)
    return {"upper": torch.triu, "lower": torch.tril}[triangle](out) if triangle else out


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    held = (torch.as_tensor(x, device=name) for x in data.inputs)
    data.check(bench(product_call(product, data.params))(*held).cpu().numpy())
