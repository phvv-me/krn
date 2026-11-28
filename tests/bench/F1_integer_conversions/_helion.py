"""Correctness folder F1 (integers) in Helion: each 16-bit pattern, held as int16, narrowed to int8 by torch's cast (the
low eight bits) and converted to float16 by torch's cast (round to nearest, ties to even), over 512-element tiles: the
1-D elementwise form of upstream examples/add.py (revision v1.6.0), each tile writing its rows of two columns."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def convert(codes: torch.Tensor) -> torch.Tensor:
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
    data.check(to_numpy(bench(convert)(hold(codes.view(np.int16), "cuda"))))
