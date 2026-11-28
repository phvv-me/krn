"""KernelBench level 1, problem 12 in Helion: C = diag(A) @ B, row i of B scaled by A[i], as a[row] * b.

The flat elementwise form of Helion's examples/add.py (revision v1.6.0): one hl.tile over B viewed flat in
16384-element tiles with 8 warps, each element's row scale gathered from A by its flat index over the row length, as
examples/gather_gemv.py indexes by tile.index; the ragged last tile masked by the compiler, FMA contraction off; float32
throughout."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[16384], num_warps=8, _triton_config_enable_fp_fusion=False))
def diag_matmul_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    cols = b.size(0) // a.size(0)
    out = torch.empty_like(b)
    for tile in hl.tile(b.size(0)):
        out[tile] = a[tile.index // cols] * b[tile]
    return out


def diag_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return diag_matmul_kernel(a, b.view(-1)).view(b.shape)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(diag_matmul)(a, b)))
