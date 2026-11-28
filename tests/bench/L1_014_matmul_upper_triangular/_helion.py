"""KernelBench level 1, problem 14 in Helion: C = triu(A @ B) of two float32 N x N matrices.

The kernel of Helion's examples/matmul.py (revision v1.6.0) with a fixed Config: output tiles of 128 by 128 in groups
of 8 for L2 reuse, K in steps of 32, the ragged edges masked by the compiler, and torch.addmm lowered to a Triton dot
at IEEE float32 with FMA contraction off. A tile wholly below the diagonal skips the product and stores zeros; a tile
the diagonal crosses keeps its entries on and above it. The inputs are not assumed triangular, so each kept entry sums
over the whole of K."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    config=helion.Config(
        block_sizes=[128, 128, 32], l2_groupings=[8], num_warps=8, num_stages=3, _triton_config_enable_fp_fusion=False
    ),
)
def triu_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        if tile_m.begin > tile_n.end - 1:
            out[tile_m, tile_n] = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        else:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = torch.where(tile_m.index[:, None] <= tile_n.index[None, :], acc, 0.0)
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(triu_matmul)(a, b)))
