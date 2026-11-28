"""Correctness folder F8 in eager PyTorch: every byte viewed as each of torch's four float8 dtypes (float8_e4m3fn,
float8_e4m3fnuz, float8_e5m2, float8_e5m2fnuz) and widened to float32 by torch's cast; on CUDA."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

FAMILIES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2, torch.float8_e5m2fnuz)


def decode(codes: torch.Tensor) -> torch.Tensor:
    return torch.stack([codes.view(family).float() for family in FAMILIES], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(decode)(hold(codes, name))))
