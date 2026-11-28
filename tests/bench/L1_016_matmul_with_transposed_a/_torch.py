"""KernelBench level 1, problem 16 in eager PyTorch: `torch.matmul` of the transposed A with B, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def matmul_at_b(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a.T, b)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    a, b = (torch.as_tensor(t, device=name) for t in data.inputs)
    data.check(bench(matmul_at_b)(a, b).cpu().numpy())
