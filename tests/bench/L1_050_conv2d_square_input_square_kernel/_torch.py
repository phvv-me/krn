"""KernelBench level 1, problem 50 in PyTorch: `torch.nn.functional.conv2d`, the same weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device

STRIDE, PADDING, DILATION, GROUPS = (4, 4), (2, 2), (1, 1), 1


def conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.conv2d(x, w, stride=STRIDE, padding=PADDING, dilation=DILATION, groups=GROUPS)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x, w = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(conv2d)(x, w).cpu().numpy())
