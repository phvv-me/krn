"""Correctness folder R1 in eager PyTorch: the inclusive int32 cumulative sum by `torch.cumsum` with
`dtype=torch.int32`, whose partial sums wrap, and the exclusive sum as the inclusive sum less the value (as the NumPy
version forms it), on CUDA or MPS. An integer scan is exact, so it needs no wider accumulator; int32 keeps the wrap the
reference states."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

MULTIPLIER = np.uint64(2654435761)


def cumsums(x: torch.Tensor) -> torch.Tensor:
    inclusive = torch.cumsum(x, dim=0, dtype=torch.int32)
    return torch.stack((inclusive, inclusive - x), dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    values = ((codes.astype(np.uint64) * MULTIPLIER) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    data.check(to_numpy(bench(cumsums)(hold(values, name))).astype(np.float64))
