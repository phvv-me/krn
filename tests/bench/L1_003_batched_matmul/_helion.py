"""KernelBench level 1, problem 3 in Helion: the batched product C[p] = A[p] @ B[p] of float32 matrices.

The kernel of Helion's examples/bmm.py (revision v1.6.0) with a fixed Config: one matrix of the batch by output tiles
of 128 by 128 in groups of 8 for L2 reuse, K in steps of 32, the ragged edges masked by the compiler, and torch.baddbmm
lowered to a Triton dot at IEEE float32 with FMA contraction off."""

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
        block_sizes=[1, 128, 128, 32],
        l2_groupings=[8],
        num_warps=8,
        num_stages=3,
        _triton_config_enable_fp_fusion=False,
    ),
)
def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    batch, m, k = a.size()
    n = b.size(2)
    out = torch.empty([batch, m, n], dtype=torch.float32, device=a.device)
    for tile_p, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_p, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(acc, a[tile_p, tile_m, tile_k], b[tile_p, tile_k, tile_n])
        out[tile_p, tile_m, tile_n] = acc
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(bmm)(a, b)))
