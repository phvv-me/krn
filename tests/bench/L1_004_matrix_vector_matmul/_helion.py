"""KernelBench level 1, problem 4 in Helion: the matrix-vector product y = A @ x, returned as a column.

A bandwidth-bound row reduction, not a GEMM: longsum_manual of Helion's examples/long_sum.py (revision v1.6.0) with
each tile of A multiplied by its tile of x, one program per 2 rows walking K in 2048-column tiles into a float32
accumulator of the tile's shape, summed once after the loop; 8 warps, FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[2048, 2], num_warps=8, _triton_config_enable_fp_fusion=False))
def matvec_kernel(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, k = a.size()
    out = torch.empty([m], dtype=torch.float32, device=a.device)
    block_k = hl.register_block_size(k)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, block_k], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = acc + a[tile_m, tile_k] * x[tile_k][None, :]
        out[tile_m] = acc.sum(-1)
    return out


def matvec(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return matvec_kernel(a, x).unsqueeze(1)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    a, x = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(matvec)(a, x)))
