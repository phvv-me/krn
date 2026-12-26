"""KernelBench level 1, the products of a matrix in Helion, for the problems that are the product of two
matrices, leading axes of A flattened into rows.

The kernel of Helion's examples/matmul.py (revision v1.6.0) with a fixed Config: output tiles of 128 by 128 in groups
of 8 for L2 reuse, K in steps of 32, the ragged edges masked by the compiler, and torch.addmm lowered to a Triton dot
at IEEE float32 with FMA contraction off. A transposed operand is passed as its view and read through its strides."""

from functools import partial

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

from tests.bench.L1_matmul.common import matrix_shapes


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


def leading(a: torch.Tensor, b: torch.Tensor, transposed: bool = False) -> torch.Tensor:
    if transposed:
        return matmul(a.T, b)
    left, right, out = matrix_shapes(a.shape, b.shape)
    return matmul(a.view(left), b.view(right)).view(out)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    if len(data.inputs) != 2 or data.inputs[0].ndim < 2 or data.inputs[1].ndim > 2:
        pytest.skip("unsupported: Helion publishes the product of two matrices, and this problem is another product")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(partial(leading, transposed=data.params.get("transposed", False)))(a, b)))
