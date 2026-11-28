"""KernelBench level 1, problem 12 in eager PyTorch: the diagonal product as a broadcast row scaling, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def diag_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.unsqueeze(1) * b


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    a, b = (torch.as_tensor(x, device=name) for x in data.inputs)
    data.check(bench(diag_matmul)(a, b).cpu().numpy())
