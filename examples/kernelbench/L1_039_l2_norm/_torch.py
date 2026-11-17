"""KernelBench level 1, problem 39 in eager PyTorch: L2 normalization over dimension 1, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    return x / torch.norm(x, p=2, dim=1, keepdim=True)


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
    data.check(bench(l2_norm)(torch.as_tensor(x, device=name)).cpu().numpy())
