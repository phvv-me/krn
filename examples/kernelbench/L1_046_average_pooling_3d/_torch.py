"""KernelBench level 1, problem 46 in eager PyTorch: 3D average pooling, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup

KERNEL, STRIDE, PADDING = 3, 2, 1


def avg_pool3d(x: torch.Tensor) -> torch.Tensor:
    return F.avg_pool3d(x, KERNEL, STRIDE, PADDING)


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
    (x,) = data.inputs
    data.check(bench(avg_pool3d)(torch.as_tensor(x, device=name)).cpu().numpy())
