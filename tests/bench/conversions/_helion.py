"""Conversions in Helion by torch's dtype casts, over 512-element tiles, the 1-D elementwise form of upstream
examples/add.py (revision v1.6.0): every 16-bit pattern as float16 and as bfloat16 widened to float32, and the float16
values narrowed to bfloat16 (round to nearest, ties to even) and widened back, or held as int16, narrowed to int8 (the
low eight bits) and converted to float16. Each tile writes its rows of columns; FMA contraction off."""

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
def convert_floats(half: torch.Tensor, brain: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([half.size(0), 3], dtype=torch.float32, device=half.device)
    for tile in hl.tile(half.size(0)):
        out[tile, 0] = half[tile].to(torch.float32)
        out[tile, 1] = half[tile].to(torch.bfloat16).to(torch.float32)
        out[tile, 2] = brain[tile].to(torch.float32)
    return out


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def convert_integers(codes: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([codes.size(0), 2], dtype=torch.float32, device=codes.device)
    for tile in hl.tile(codes.size(0)):
        out[tile, 0] = codes[tile].to(torch.int8).to(torch.float32)
        out[tile, 1] = codes[tile].to(torch.float16).to(torch.float32)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    if data.params["kind"] == "integers":
        result = bench(convert_integers)(hold(codes.view(np.int16), "cuda"))
    else:
        half, brain = hold(codes.view(np.float16), "cuda"), hold(codes.view(ml_dtypes.bfloat16), "cuda")
        result = bench(convert_floats)(half, brain)
    data.check(to_numpy(result))
