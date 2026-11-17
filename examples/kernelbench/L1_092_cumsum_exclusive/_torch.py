"""KernelBench level 1, problem 92 in eager PyTorch: the exclusive cumulative sum, `cumsum` then a shift,
on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def cumsum_exclusive(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((torch.zeros_like(x[:, :1]), torch.cumsum(x[:, :-1], dim=1)), dim=1)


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
    data.check(bench(cumsum_exclusive)(torch.as_tensor(x, device=name)).cpu().numpy())
