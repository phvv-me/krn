"""GPU MODE problem 5 in eager PyTorch: `torch.sum`, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def total(x: torch.Tensor) -> torch.Tensor:
    return x.sum().reshape(1)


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
    data.check(bench(total)(torch.as_tensor(x, device=name)).cpu().numpy())
