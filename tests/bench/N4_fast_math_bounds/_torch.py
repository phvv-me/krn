"""Correctness folder N4 in eager PyTorch: the reciprocal square root by `torch.rsqrt`, torch's one form of it (CUDA's
rsqrtf, or Metal's rsqrt on MPS), which stands in for an opt-in approximate form since torch has none; checked against
the float64 reference within the folder's manifest tolerance."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def rsqrt(x: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(x)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(rsqrt)(hold(x, name))))
