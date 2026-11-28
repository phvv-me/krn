"""Correctness folder F7 (packed float words) in Helion: each 32-bit word of common.py viewed as two float16 lanes and
as two bfloat16 lanes and copied tile by tile; Helion has no f16x2 type, so the copy of the word's two 16-bit float
lanes stands in for the packed word. 512-lane tiles, the 1-D elementwise form of upstream examples/add.py (revision
v1.6.0)."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def copy_lanes(half: torch.Tensor, brain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    half_out, brain_out = torch.empty_like(half), torch.empty_like(brain)
    for tile in hl.tile(half.size(0)):
        half_out[tile] = half[tile]
        brain_out[tile] = brain[tile]
    return half_out, brain_out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = hold((codes.astype(np.uint32) | (partners << 16)).view(np.int32), "cuda")
    copies = bench(copy_lanes)(words.view(torch.float16), words.view(torch.bfloat16))
    data.check(np.stack([to_numpy(copy).view(np.uint32) for copy in copies], axis=1).astype(np.float64))
