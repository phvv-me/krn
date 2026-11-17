"""KernelBench level 1, problem 32 in eager PyTorch: HardTanh, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def hardtanh(x: torch.Tensor) -> torch.Tensor:
    return F.hardtanh(x, min_val=-1.0, max_val=1.0)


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
    data.check(bench(hardtanh)(torch.as_tensor(x, device=name)).cpu().numpy())
