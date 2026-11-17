"""GPU MODE problem 3 in eager PyTorch: `torch.bincount` with 256 bins, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def histogram(codes: torch.Tensor) -> torch.Tensor:
    return torch.bincount(codes.long(), minlength=256)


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
    (codes,) = data.inputs
    data.check(bench(histogram)(torch.as_tensor(codes, device=name)).cpu().numpy())
