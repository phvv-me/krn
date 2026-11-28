"""KernelBench level 1, the poolings in eager PyTorch: `F.max_pool<rank>d` and `F.avg_pool<rank>d`, on CUDA or MPS."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device


def pool(x: torch.Tensor, kind: str, kernel: int, stride: int, padding: int = 0, dilation: int = 1) -> torch.Tensor:
    rank = x.ndim - 2
    if kind == "max":
        return getattr(F, f"max_pool{rank}d")(x, kernel, stride, padding, dilation)
    return getattr(F, f"avg_pool{rank}d")(x, kernel, stride, padding)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(partial(pool, **data.params))(torch.as_tensor(x, device=name)).cpu().numpy())
