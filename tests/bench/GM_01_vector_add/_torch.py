"""GPU MODE problem 1 in eager PyTorch: the elementwise sum, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    a, b = data.inputs
    data.check(bench(vector_add)(torch.as_tensor(a, device=name), torch.as_tensor(b, device=name)).cpu().numpy())
