"""KernelBench level 1, the convolutions in PyTorch: `F.conv<rank>d` and `F.conv_transpose<rank>d`, the same
weights, on CUDA or MPS."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device


def conv(
    x: torch.Tensor,
    w: torch.Tensor,
    transposed: bool = False,
    padding: int | list[int] = 0,
    dilation: int | list[int] = 1,
) -> torch.Tensor:
    function = getattr(F, f"conv{'_transpose' if transposed else ''}{x.ndim - 2}d")
    return function(x, w, padding=padding, dilation=dilation)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x, w = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(partial(conv, **data.params))(x, w).cpu().numpy())
