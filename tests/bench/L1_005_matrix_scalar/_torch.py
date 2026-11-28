"""KernelBench level 1, problem 5 in eager PyTorch: A * 3.14, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def matrix_scalar(a: torch.Tensor) -> torch.Tensor:
    return a * 3.14


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (a,) = data.inputs
    data.check(bench(matrix_scalar)(torch.as_tensor(a, device=name)).cpu().numpy())
