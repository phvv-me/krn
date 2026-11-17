"""KernelBench level 1, problem 80 in PyTorch: `torch.nn.functional.conv2d`, the same weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup

STRIDE, PADDING, DILATION, GROUPS = (1, 1), (2, 4), (2, 3), 1


def conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.conv2d(x, w, stride=STRIDE, padding=PADDING, dilation=DILATION, groups=GROUPS)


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
    data.check(bench(conv2d)(x, w).cpu().numpy())
