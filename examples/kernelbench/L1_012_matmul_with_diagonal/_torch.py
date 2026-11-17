"""KernelBench level 1, problem 12 in eager PyTorch: the diagonal product as a broadcast row scaling, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def diag_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.unsqueeze(1) * b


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
    a, b = (torch.as_tensor(x, device=name) for x in data.inputs)
    data.check(bench(diag_matmul)(a, b).cpu().numpy())
