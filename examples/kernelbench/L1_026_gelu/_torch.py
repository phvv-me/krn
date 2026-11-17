"""KernelBench level 1, problem 26 in eager PyTorch: `torch.nn.functional.gelu`, the exact erf form, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def gelu(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x)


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
    data.check(bench(gelu)(torch.as_tensor(x, device=name)).cpu().numpy())
