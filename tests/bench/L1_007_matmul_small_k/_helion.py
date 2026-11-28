"""KernelBench level 1, problem 7 in Helion: C = A @ B of float32 matrices with a small inner dimension.

The kernel of Helion's examples/matmul.py (revision v1.6.0) with a fixed Config: output tiles of 128 by 128 in groups
of 8 for L2 reuse, K in steps of 32, the ragged edges masked by the compiler, and torch.addmm lowered to a Triton dot at
IEEE float32 with FMA contraction off. K is short (64 at kb), so each tile takes two K steps and the output write is the
cost; one torch.mm over the whole K ran 3.4 times slower on the RTX 4090 (2026-11-24)."""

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
def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(matmul)(a, b)))
