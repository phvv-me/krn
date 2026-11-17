"""KernelBench level 1, problem 34 in eager PyTorch: `instance_norm` with unit scale and zero shift, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def instance_norm(x: torch.Tensor) -> torch.Tensor:
    return F.instance_norm(x, eps=1e-5)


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
    data.check(bench(instance_norm)(torch.as_tensor(x, device=name)).cpu().numpy())
