"""KernelBench level 1, problem 4 in eager PyTorch: `torch.matmul` of a matrix and a vector, on CUDA or MPS,
as a column."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def matvec(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a, x).unsqueeze(1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    a, x = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(matvec)(a, x).cpu().numpy())
