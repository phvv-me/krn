"""Correctness folder F2 in Helion: every float16 pattern widened to float32 by torch's cast, and its absolute value and
negation in float16 (`torch.abs`, unary minus), over 512-element tiles: the 1-D elementwise form of upstream
examples/add.py (revision v1.6.0), each tile writing its rows of three columns."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def patterns(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([x.size(0), 3], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile, 0] = x[tile].to(torch.float32)
        out[tile, 1] = torch.abs(x[tile]).to(torch.float32)
        out[tile, 2] = (-x[tile]).to(torch.float32)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(patterns)(hold(codes.view(np.float16), "cuda"))))
