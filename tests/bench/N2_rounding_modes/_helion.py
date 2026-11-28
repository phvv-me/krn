"""Correctness folder N2 in Helion: every float16 pattern widened to float32, then `torch.floor`, `torch.ceil`,
`torch.trunc`, `torch.round` (ties to even) and round_away, over 512-element tiles: the 1-D elementwise form of upstream
examples/add.py (revision v1.6.0). torch has no round-half-away function, so the plain idiom stands in for it:
floor(|x| + 1/2) with the sign of x, exact here since |x| + 1/2 is exact in float32 for every float16 value."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def rounded(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([x.size(0), 5], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile].to(torch.float32)
        out[tile, 0] = torch.floor(v)
        out[tile, 1] = torch.ceil(v)
        out[tile, 2] = torch.trunc(v)
        out[tile, 3] = torch.round(v)
        out[tile, 4] = torch.copysign(torch.floor(torch.abs(v) + 0.5), v)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(rounded)(hold(codes.view(np.float16), "cuda"))))
