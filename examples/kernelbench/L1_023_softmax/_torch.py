"""KernelBench level 1, problem 23 in eager PyTorch: `torch.softmax` over dimension 1, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x, dim=1)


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
    data.check(bench(softmax_rows)(torch.as_tensor(x, device=name)).cpu().numpy())
