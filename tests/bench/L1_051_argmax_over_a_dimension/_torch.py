"""KernelBench level 1, problem 51 in eager PyTorch: `torch.argmax` over dimension 1, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def argmax_dim1(x: torch.Tensor) -> torch.Tensor:
    return torch.argmax(x, dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(argmax_dim1)(torch.as_tensor(x, device=name)).cpu().numpy())
