"""KernelBench level 1, problem 93 in eager PyTorch: `torch.cumsum` of x times the kept mask, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def masked_cumsum(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x * (mask >= 0.5), dim=1)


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
    x, mask = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(masked_cumsum)(x, mask).cpu().numpy())
