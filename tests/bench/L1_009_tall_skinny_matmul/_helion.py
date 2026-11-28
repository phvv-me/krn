"""KernelBench level 1, problem 9 in Helion: the tall and skinny product C = A @ B of float32 matrices, in one K step.

The kernel of Helion's examples/matmul.py (revision v1.6.0) with its K loop gone: each output tile reads whole rows
of A and whole columns of B (K is static and short, padded by the compiler to a power of two) into one torch.mm,
lowered to a Triton dot at IEEE float32 with FMA contraction off. A fixed Config of 128 by 128 output tiles and 8 warps;
the output write is the cost."""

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
    config=helion.Config(block_sizes=[128, 128], num_warps=8, num_stages=1, _triton_config_enable_fp_fusion=False),
)
def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m = a.size(0)
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = torch.mm(a[tile_m, :], b[:, tile_n])
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(matmul)(a, b)))
