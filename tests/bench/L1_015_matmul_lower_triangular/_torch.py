"""KernelBench level 1, problem 15 in eager PyTorch: `torch.tril` of the product of two square matrices,
on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def tril_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.tril(torch.matmul(a, b))


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    a, b = (torch.as_tensor(x, device=name) for x in data.inputs)
    data.check(bench(tril_matmul)(a, b).cpu().numpy())
