"""KernelBench level 1, problem 20 in eager PyTorch: Leaky ReLU, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def leaky_relu(x: torch.Tensor) -> torch.Tensor:
    return F.leaky_relu(x, negative_slope=0.01)


def _best_device() -> str | None:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return None


@setup
def check(data, bench):
    if (name := _best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(leaky_relu)(torch.as_tensor(x, device=name)).cpu().numpy())
