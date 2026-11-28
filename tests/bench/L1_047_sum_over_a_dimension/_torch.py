"""KernelBench level 1, problem 47 in eager PyTorch: `torch.sum` over dimension 1 with keepdim, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def sum_over_dim1(x: torch.Tensor) -> torch.Tensor:
    return torch.sum(x, dim=1, keepdim=True)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(sum_over_dim1)(torch.as_tensor(x, device=name)).cpu().numpy())
