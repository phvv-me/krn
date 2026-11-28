"""GPU MODE problem 7 in eager PyTorch: `Tensor.t()` made contiguous, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def transpose(x: torch.Tensor) -> torch.Tensor:
    return x.t().contiguous()


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(transpose)(torch.as_tensor(x, device=name)).cpu().numpy())
