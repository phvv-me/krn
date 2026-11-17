"""KernelBench level 1, problem 2 in eager PyTorch: `torch.matmul` of two float32 rectangular matrices, on CUDA
or MPS."""

import pytest
import torch
from kbench import setup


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
    data.check(bench(torch.matmul)(a, b).cpu().numpy())
