"""KernelBench level 1, problem 53 in eager PyTorch: `torch.min` over dimension 1, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def min_dim1(x: torch.Tensor) -> torch.Tensor:
    return torch.min(x, dim=1)[0]


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(min_dim1)(torch.as_tensor(x, device=name)).cpu().numpy())
