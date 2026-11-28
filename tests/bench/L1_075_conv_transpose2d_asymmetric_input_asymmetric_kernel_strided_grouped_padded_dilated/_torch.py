"""KernelBench level 1, problem 75 in PyTorch: `F.conv_transpose2d`, the same weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 3), (1, 2), (0, 0), (2, 1), 4


def conv_transpose2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.conv_transpose2d(
        x, w, stride=STRIDE, padding=PADDING, output_padding=OUTPUT_PADDING, groups=GROUPS, dilation=DILATION
    )


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x, w = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(conv_transpose2d)(x, w).cpu().numpy())
