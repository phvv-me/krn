"""KernelBench level 1, problem 90 in eager PyTorch: `torch.cumprod` along the row, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def cumprod_rows(x: torch.Tensor) -> torch.Tensor:
    return torch.cumprod(x, dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(cumprod_rows)(torch.as_tensor(x, device=name)).cpu().numpy())
