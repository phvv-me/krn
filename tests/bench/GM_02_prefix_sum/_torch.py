"""GPU MODE problem 2 in eager PyTorch: `torch.cumsum`, on CUDA or MPS. A half input accumulates in float32 and is
stored back in its own type, since a running sum in half loses the problem's accuracy within a few thousand steps."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def prefix_sum(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x, dim=0, dtype=torch.float32).to(x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(prefix_sum)(hold(x, name))))
