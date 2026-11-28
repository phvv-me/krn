"""Correctness folder F5 in Helion: each pattern's bytes as two int8 operands, and `+`, `-` and `*` on int8 tiles,
which wrap in two's complement, over 512-element tiles: the 1-D elementwise form of upstream examples/add.py
(revision v1.6.0), each tile writing its rows of three columns."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def wrap_ops(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([a.size(0), 3], dtype=torch.int8, device=a.device)
    for tile in hl.tile(a.size(0)):
        out[tile, 0] = a[tile] + b[tile]
        out[tile, 1] = a[tile] - b[tile]
        out[tile, 2] = a[tile] * b[tile]
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a, b = (hold(np.ascontiguousarray(pairs[:, byte]).view(np.int8), "cuda") for byte in (1, 0))
    data.check(to_numpy(bench(wrap_ops)(a, b)))
