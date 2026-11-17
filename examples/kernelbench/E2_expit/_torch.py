"""Special function folder E2 in eager PyTorch: expit as torch.sigmoid, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def expit(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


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
    data.check(bench(expit)(torch.as_tensor(x, device=name)).cpu().numpy())
