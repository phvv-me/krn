"""Correctness folder F6 in Helion: each byte's low 8, 4 and 2 bits read signed and unsigned, over 512-element tiles:
the 1-D elementwise form of upstream examples/add.py (revision v1.6.0). Helion lowers no sub-byte integer type, so
each width is the plain idiom that stands in for one: the low bits masked for the unsigned reading, and shifted to the
top of an int32 and arithmetically shifted back for the two's complement reading."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def widths(codes: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([codes.size(0), 6], dtype=torch.int32, device=codes.device)
    for tile in hl.tile(codes.size(0)):
        x = codes[tile].to(torch.int32)
        out[tile, 0] = (x << 24) >> 24
        out[tile, 1] = x
        out[tile, 2] = (x << 28) >> 28
        out[tile, 3] = x & 15
        out[tile, 4] = (x << 30) >> 30
        out[tile, 5] = x & 3
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(widths)(hold(codes, "cuda"))))
