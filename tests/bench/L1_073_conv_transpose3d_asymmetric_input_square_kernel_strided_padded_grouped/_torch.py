"""KernelBench level 1, problem 73 in PyTorch: `F.conv_transpose3d`, the same weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 2, 2), (1, 1, 1), (0, 0, 0), (1, 1, 1), 4


def conv_transpose3d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.conv_transpose3d(
        x, w, stride=STRIDE, padding=PADDING, output_padding=OUTPUT_PADDING, groups=GROUPS, dilation=DILATION
    )


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x, w = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(conv_transpose3d)(x, w).cpu().numpy())
