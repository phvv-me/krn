"""Correctness folder F5 (division) in Helion: Python's floor quotient and remainder of every int8 pair, by
`torch.div(rounding_mode="floor")` and `torch.remainder` on int8 tiles, over 512-element tiles: the 1-D elementwise
form of upstream examples/add.py (revision v1.6.0). A refused pair (a zero divisor, or the signed minimum over -1) is
divided by one so no lane faults, and its row is NaN, as in common.py."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def divide(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([a.size(0), 2], dtype=torch.float32, device=a.device)
    for tile in hl.tile(a.size(0)):
        dividend, divisor = a[tile], b[tile]
        refused = (divisor == 0) | ((dividend == -128) & (divisor == -1))
        divisor = torch.where(refused, torch.ones_like(divisor), divisor)
        quotient = torch.div(dividend, divisor, rounding_mode="floor")
        out[tile, 0] = torch.where(refused, torch.nan, quotient.to(torch.float32))
        out[tile, 1] = torch.where(refused, torch.nan, torch.remainder(dividend, divisor).to(torch.float32))
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a, b = (hold(np.ascontiguousarray(pairs[:, byte]).view(np.int8), "cuda") for byte in (1, 0))
    data.check(to_numpy(bench(divide)(a, b)))
