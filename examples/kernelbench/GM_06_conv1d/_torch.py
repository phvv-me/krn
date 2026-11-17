"""GPU MODE problem 6 in eager PyTorch: `torch.nn.functional.conv1d` with one channel, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def conv1d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.conv1d(x.reshape(1, 1, -1), w.reshape(1, 1, -1)).reshape(-1)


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
    x, w = data.inputs
    data.check(bench(conv1d)(torch.as_tensor(x, device=name), torch.as_tensor(w, device=name)).cpu().numpy())
