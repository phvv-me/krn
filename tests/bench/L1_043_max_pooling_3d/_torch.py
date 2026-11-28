"""KernelBench level 1, problem 43 in eager PyTorch: 3D max pooling, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device

KERNEL, STRIDE, PADDING, DILATION = 3, 2, 1, 3


def max_pool3d(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool3d(x, KERNEL, STRIDE, PADDING, DILATION)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(max_pool3d)(torch.as_tensor(x, device=name)).cpu().numpy())
