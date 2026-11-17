"""KernelBench level 1, problem 16 in eager PyTorch: `torch.matmul` of the transposed A with B, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def matmul_at_b(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a.T, b)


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
    a, b = (torch.as_tensor(t, device=name) for t in data.inputs)
    data.check(bench(matmul_at_b)(a, b).cpu().numpy())
