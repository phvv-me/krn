"""KernelBench level 1, the convolutions in PyTorch: `F.conv<rank>d` and `F.conv_transpose<rank>d`, the same
weights, on CUDA or MPS."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device

type Axes = int | list[int]


def conv(
    x: torch.Tensor,
    w: torch.Tensor,
    transposed: bool = False,
    stride: Axes = 1,
    padding: Axes = 0,
    dilation: Axes = 1,
    groups: int = 1,
    output_padding: Axes = 0,
    depthwise: bool = False,
) -> torch.Tensor:
    function = getattr(F, f"conv{'_transpose' if transposed else ''}{x.ndim - 2}d")
    extra = {"output_padding": output_padding} if transposed else {}
    groups = x.shape[1] if depthwise else groups
    return function(x, w, stride=stride, padding=padding, dilation=dilation, groups=groups, **extra)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x, w = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(partial(conv, **data.params))(x, w).cpu().numpy())
