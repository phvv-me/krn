"""KernelBench level 1, problem 5 in Helion: the matrix times the scalar 3.14, as v * 3.14.

The flat elementwise form of Helion's examples/add.py (revision v1.6.0): one hl.tile over the matrix viewed flat in
16384-element tiles with 8 warps, the ragged last tile masked by the compiler, FMA contraction off; float32
throughout."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[16384], num_warps=8, _triton_config_enable_fp_fusion=False))
def scale_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 3.14
    return out


def matrix_scalar(a: torch.Tensor) -> torch.Tensor:
    return scale_kernel(a.view(-1)).view(a.shape)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (a,) = data.inputs
    data.check(to_numpy(bench(matrix_scalar)(hold(a, "cuda"))))
