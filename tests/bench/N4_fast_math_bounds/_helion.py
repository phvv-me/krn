"""Correctness folder N4 in Helion: the reciprocal square root by `torch.rsqrt` over 512-element tiles, the 1-D
elementwise form of upstream examples/add.py (revision v1.6.0), which Helion lowers to libdevice's approximate
__nv_rsqrtf; checked against the float64 reference within the folder's manifest tolerance. The tile, 512 elements with
8 warps, is E1_exp's, the fastest at the timed size of its sweep on the RTX 5080 (Helion 1.6.0, 2026-11-24)."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def rsqrt(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.rsqrt(x[tile])
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(rsqrt)(hold(x, "cuda"))))
