"""KernelBench level 1, problem 76 in PyTorch: `F.conv1d`, the same weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def conv1d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.conv1d(x, w, stride=3, padding=0, dilation=4, groups=1)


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
    x, w = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(conv1d)(x, w).cpu().numpy())
