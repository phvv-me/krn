"""KernelBench level 1, problem 88 in eager PyTorch: MinGPT's tanh GELU as written in its model, on CUDA or MPS."""

import math

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def new_gelu(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(new_gelu)(torch.as_tensor(x, device=name)).cpu().numpy())
