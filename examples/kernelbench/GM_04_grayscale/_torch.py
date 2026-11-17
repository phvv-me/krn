"""GPU MODE problem 4 in eager PyTorch: the BT.601 luma as a matrix-vector product, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def grayscale(rgb: torch.Tensor) -> torch.Tensor:
    weights = torch.tensor([0.299, 0.587, 0.114], device=rgb.device)
    return rgb @ weights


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
    (rgb,) = data.inputs
    data.check(bench(grayscale)(torch.as_tensor(rgb, device=name)).cpu().numpy())
