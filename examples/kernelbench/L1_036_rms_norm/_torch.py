"""KernelBench level 1, problem 36 in eager PyTorch: RMS normalization over dimension 1, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-5)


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
    data.check(bench(rms_norm)(torch.as_tensor(x, device=name)).cpu().numpy())
