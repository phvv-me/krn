"""KernelBench level 1, problem 5 in eager PyTorch: A * 3.14, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def matrix_scalar(a: torch.Tensor) -> torch.Tensor:
    return a * 3.14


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
    (a,) = data.inputs
    data.check(bench(matrix_scalar)(torch.as_tensor(a, device=name)).cpu().numpy())
