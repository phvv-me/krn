"""KernelBench level 1, problems 86 and 87 in PyTorch: `torch.nn.functional.conv2d` for the depthwise stage and then the
pointwise stage, or the pointwise stage alone, with the same weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device

PADDING = 1


def depthwise_separable(x: torch.Tensor, depthwise: torch.Tensor, pointwise: torch.Tensor) -> torch.Tensor:
    mid = F.conv2d(x, depthwise, stride=1, padding=PADDING, groups=x.shape[1])
    return F.conv2d(mid, pointwise)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    held = [torch.as_tensor(v, device=name) for v in data.inputs]
    data.check(bench(F.conv2d if len(held) == 2 else depthwise_separable)(*held).cpu().numpy())
