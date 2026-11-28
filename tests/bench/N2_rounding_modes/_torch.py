"""Correctness folder N2 in eager PyTorch: every float16 pattern widened to float32, then `torch.floor`, `torch.ceil`,
`torch.trunc`, `torch.round` (ties to even) and round_away. torch has no round-half-away function, so the plain idiom
stands in for it: floor(|x| + 1/2) with the sign of x, exact here since |x| + 1/2 is exact in float32 for every float16
value; on CUDA or MPS."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def rounded(x: torch.Tensor) -> torch.Tensor:
    v = x.float()
    away = torch.copysign(torch.floor(v.abs() + 0.5), v)
    return torch.stack([torch.floor(v), torch.ceil(v), torch.trunc(v), torch.round(v), away], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(rounded)(hold(codes.view(np.float16), name))))
