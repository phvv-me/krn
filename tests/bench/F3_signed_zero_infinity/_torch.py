"""Correctness folder F3 in eager PyTorch: every float16 pattern widened to float32 (exact), then
`torch.copysign(1, x)`, `torch.signbit(x)`, x == 0 and `torch.isnan(x)`. The sign of a NaN is unspecified
(numerics.md), so a NaN row's sign columns are NaN, set on the device from its own NaN test; on CUDA or MPS."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def signs(x: torch.Tensor) -> torch.Tensor:
    v = x.float()
    nan = v.isnan()
    unit = torch.where(nan, torch.nan, torch.copysign(torch.ones_like(v), v))
    negative = torch.where(nan, torch.nan, v.signbit().float())
    return torch.stack([unit, negative, (v == 0).float(), nan.float()], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(signs)(hold(codes.view(np.float16), name))))
