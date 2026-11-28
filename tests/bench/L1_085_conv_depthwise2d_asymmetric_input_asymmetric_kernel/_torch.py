"""KernelBench level 1, problem 85 in PyTorch: `torch.nn.functional.conv2d` with one group per channel and the same
weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device


def depthwise_conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.conv2d(x, w, stride=1, padding=0, dilation=1, groups=x.shape[1])


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x, w = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(depthwise_conv2d)(x, w).cpu().numpy())
