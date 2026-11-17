"""GPU MODE problem 1 in eager PyTorch: the elementwise sum, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b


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
    a, b = data.inputs
    data.check(bench(vector_add)(torch.as_tensor(a, device=name), torch.as_tensor(b, device=name)).cpu().numpy())
