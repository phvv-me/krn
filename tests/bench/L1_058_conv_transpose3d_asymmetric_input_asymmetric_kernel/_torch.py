"""KernelBench level 1, problem 58 in PyTorch: `F.conv_transpose3d`, the same weights, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device


def conv_transpose3d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.conv_transpose3d(x, w, stride=1, padding=0, output_padding=0, groups=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x, w = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(conv_transpose3d)(x, w).cpu().numpy())
