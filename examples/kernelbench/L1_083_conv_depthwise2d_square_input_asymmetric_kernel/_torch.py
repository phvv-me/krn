"""KernelBench level 1, problem 83 in PyTorch: `torch.nn.functional.conv2d` with one group per channel and the same
weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def depthwise_conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.conv2d(x, w, stride=1, padding=0, dilation=1, groups=x.shape[1])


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
    x, w = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(depthwise_conv2d)(x, w).cpu().numpy())
