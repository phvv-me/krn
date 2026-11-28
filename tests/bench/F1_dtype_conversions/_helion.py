"""Correctness folder F1 in Helion: every 16-bit pattern as float16 and as bfloat16, widened to float32 by torch's dtype
casts, and the float16 values narrowed to bfloat16 (round to nearest, ties to even) and widened back, over 512-element
tiles: the 1-D elementwise form of upstream examples/add.py (revision v1.6.0), each tile writing its rows of three
columns; FMA contraction off."""

import helion
import helion.language as hl
import ml_dtypes
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def convert(half: torch.Tensor, brain: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([half.size(0), 3], dtype=torch.float32, device=half.device)
    for tile in hl.tile(half.size(0)):
        out[tile, 0] = half[tile].to(torch.float32)
        out[tile, 1] = half[tile].to(torch.bfloat16).to(torch.float32)
        out[tile, 2] = brain[tile].to(torch.float32)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    half, brain = hold(codes.view(np.float16), "cuda"), hold(codes.view(ml_dtypes.bfloat16), "cuda")
    data.check(to_numpy(bench(convert)(half, brain)))
