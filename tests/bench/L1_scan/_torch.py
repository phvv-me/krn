"""The scans in eager PyTorch, on CUDA or MPS, along rows and of an int32 vector. An integer scan is exact, so it needs
no wider accumulator, and int32 keeps the wrap the reference states."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

from tests.bench.L1_scan.common import mixed


def cumprod_rows(x: torch.Tensor) -> torch.Tensor:
    return torch.cumprod(x, dim=1)


def cumsum_reverse(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x.flip(1), dim=1).flip(1)


def cumsum_exclusive(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((torch.zeros_like(x[:, :1]), torch.cumsum(x[:, :-1], dim=1)), dim=1)


def masked_cumsum(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x * (mask >= 0.5), dim=1)


def wrapped_cumsums(x: torch.Tensor) -> torch.Tensor:
    inclusive = torch.cumsum(x, dim=0, dtype=torch.int32)
    return torch.stack((inclusive, inclusive - x), dim=1)


SCANS = {
    "cumprod": cumprod_rows,
    "reverse": cumsum_reverse,
    "exclusive": cumsum_exclusive,
    "masked": masked_cumsum,
    "wrapped": wrapped_cumsums,
}


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    scan = data.params["scan"]
    inputs = [mixed(*data.inputs)] if scan == "wrapped" else data.inputs
    data.check(to_numpy(bench(SCANS[scan])(*(hold(v, name) for v in inputs))).astype(np.float64))
