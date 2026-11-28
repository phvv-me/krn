"""Correctness folder F3 in Helion: every float16 pattern widened to float32 (exact), then `torch.copysign(1, x)`,
`torch.signbit(x)`, x == 0 and `torch.isnan(x)`, over 512-element tiles: the 1-D elementwise form of upstream
examples/add.py (revision v1.6.0). The sign of a NaN is unspecified (numerics.md), so a NaN row's sign columns are NaN,
set in the kernel from its own NaN test."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def signs(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([x.size(0), 4], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile].to(torch.float32)
        nan = torch.isnan(v)
        out[tile, 0] = torch.where(nan, torch.nan, torch.copysign(torch.ones_like(v), v))
        out[tile, 1] = torch.where(nan, torch.nan, torch.signbit(v).to(torch.float32))
        out[tile, 2] = (v == 0).to(torch.float32)
        out[tile, 3] = nan.to(torch.float32)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(signs)(hold(codes.view(np.float16), "cuda"))))
