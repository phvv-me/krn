"""Special function folder E2 in eager PyTorch: i0e from torch.special, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def i0e(x: torch.Tensor) -> torch.Tensor:
    return torch.special.i0e(x)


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
    data.check(bench(i0e)(torch.as_tensor(x, device=name)).cpu().numpy())
