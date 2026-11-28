"""KernelBench level 1, problem 11 in eager PyTorch: `torch.einsum` of a 4D tensor with a matrix, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def tensor_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bijl,lk->bijk", a, b)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    a, b = (torch.as_tensor(x, device=name) for x in data.inputs)
    data.check(bench(tensor_matmul)(a, b).cpu().numpy())
