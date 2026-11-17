"""GPU MODE problem 7 in eager PyTorch: `Tensor.t()` made contiguous, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def transpose(x: torch.Tensor) -> torch.Tensor:
    return x.t().contiguous()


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
    data.check(bench(transpose)(torch.as_tensor(x, device=name)).cpu().numpy())
