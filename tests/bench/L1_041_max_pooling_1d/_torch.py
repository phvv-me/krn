"""KernelBench level 1, problem 41 in eager PyTorch: 1D max pooling, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device

KERNEL, STRIDE, PADDING, DILATION = 8, 1, 4, 3


def max_pool1d(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool1d(x, KERNEL, STRIDE, PADDING, DILATION)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(max_pool1d)(torch.as_tensor(x, device=name)).cpu().numpy())
