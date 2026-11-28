"""GPU MODE problem 4 in Helion: the BT.601 luma 0.299 r + 0.587 g + 0.114 b of n pixels laid out as n rows of three
channels, in 1024-pixel tiles with one indexed load per channel, the 1-D elementwise form of upstream examples/add.py
(revision v1.6.0); the ragged last tile is masked by the compiler, FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def grayscale(rgb: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    n = rgb.size(0)
    gray = torch.empty(n, dtype=rgb.dtype, device=rgb.device)
    for tile in hl.tile(n):
        gray[tile] = 0.299 * rgb[tile, 0] + 0.587 * rgb[tile, 1] + 0.114 * rgb[tile, 2]
    return gray


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (rgb,) = data.inputs
    data.check(to_numpy(bench(grayscale)(hold(rgb, "cuda"))))
