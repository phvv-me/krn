"""KernelBench level 1, problem 86 in PyTorch: `torch.nn.functional.conv2d` for the depthwise stage, then the
pointwise stage, with the same weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup

PADDING = 1


def depthwise_separable(x: torch.Tensor, depthwise: torch.Tensor, pointwise: torch.Tensor) -> torch.Tensor:
    mid = F.conv2d(x, depthwise, stride=1, padding=PADDING, groups=x.shape[1])
    return F.conv2d(mid, pointwise)


def _best_device() -> str | None:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return None


@setup
def check(data, bench):
    if (name := _best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x, depthwise, pointwise = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(depthwise_separable)(x, depthwise, pointwise).cpu().numpy())
