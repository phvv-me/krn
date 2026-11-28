"""Correctness folder N5 in eager PyTorch: the precise sine by `torch.sin` (CUDA's sinf, or Metal's sin on MPS), checked
against the float64 reference within the folder's manifest tolerance."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def sin(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(x)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(sin)(hold(x, name))))
