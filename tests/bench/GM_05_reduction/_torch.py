"""GPU MODE problem 5 in eager PyTorch: `torch.sum`, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def total(x: torch.Tensor) -> torch.Tensor:
    return x.sum().reshape(1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(total)(hold(x, name))))
