"""Correctness folder F4 in Helion: every float32 subnormal of both signs, copied and multiplied by two (the multiplier
of the krn version, which a multiply by one would let a compiler fold away), over 512-element tiles: the 1-D
elementwise form of upstream examples/add.py (revision v1.6.0), each tile writing its rows of four columns."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def scale(positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([positive.size(0), 4], dtype=torch.float32, device=positive.device)
    for tile in hl.tile(positive.size(0)):
        out[tile, 0] = positive[tile]
        out[tile, 1] = positive[tile] * 2.0
        out[tile, 2] = negative[tile]
        out[tile, 3] = negative[tile] * 2.0
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    positive, negative = (hold(codes.view(np.float32), "cuda") for codes in data.inputs)
    data.check(to_numpy(bench(scale)(positive, negative)))
