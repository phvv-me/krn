"""Correctness folder F5 (division) in eager PyTorch: Python's floor quotient and remainder of every int8 pair, by
`torch.div(rounding_mode="floor")` and `torch.remainder` on int8 tensors. A refused pair (a zero divisor, or the signed
minimum over -1) is divided by one so no lane faults, and its row is NaN, as in common.py; on CUDA or MPS."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def divide(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    refused = (b == 0) | ((a == -128) & (b == -1))
    divisor = torch.where(refused, 1, b)
    quotient = torch.div(a, divisor, rounding_mode="floor")
    remainder = torch.remainder(a, divisor)
    return torch.where(refused[:, None], torch.nan, torch.stack([quotient, remainder], dim=1).float())


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a, b = (hold(np.ascontiguousarray(pairs[:, byte]).view(np.int8), name) for byte in (1, 0))
    data.check(to_numpy(bench(divide)(a, b)))
