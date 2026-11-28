"""KernelBench level 1, problem 48 in Helion: the mean over dimension 1.

sum_kernel of Helion's examples/sum.py (revision v1.6.0) over the middle axis, as in L1_047: each program owns one
batch row and a tile of 128 columns, folds dim1 in 64-row tiles into a float32 accumulator and divides once by dim1;
FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1, 128, 64], num_warps=4, _triton_config_enable_fp_fusion=False))
def mean_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    b, k, n = x.size()
    out = torch.empty([b, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        acc = hl.zeros([tile_b, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + x[tile_b, tile_k, tile_n].sum(dim=1)
        out[tile_b, tile_n] = acc / k
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(mean_kernel)(hold(x, "cuda"))))
