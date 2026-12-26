"""The reductions in eager PyTorch, on CUDA or MPS: `torch.sum`, `mean`, `amax`, `amin`, `argmax` and `argmin` with dim
1, and `torch.sum` of a whole vector."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

OPS = {
    "sum": torch.sum,
    "mean": torch.mean,
    "max": torch.amax,
    "min": torch.amin,
    "argmax": torch.argmax,
    "argmin": torch.argmin,
}


def total(x: torch.Tensor) -> torch.Tensor:
    return x.sum().reshape(1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    over_dim1 = partial(OPS[data.params["op"]], dim=1, keepdim=data.params.get("keepdims", False))
    data.check(to_numpy(bench(total if data.params.get("whole") else over_dim1)(hold(x, name))))
