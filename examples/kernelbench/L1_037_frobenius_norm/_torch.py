"""KernelBench level 1, problem 37 in eager PyTorch: `torch.norm` with the Frobenius norm, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def frobenius_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / torch.norm(x, p="fro")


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
    data.check(bench(frobenius_normalize)(torch.as_tensor(x, device=name)).cpu().numpy())
