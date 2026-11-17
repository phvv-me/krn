"""Transposed-first product C = A.T @ B in float32 with Helion: A is stored as (K, M) and passed as its transposed view,
so the kernel reads it through strides with no copy. Tiles of 64 by 64, K in steps of 32, IEEE dot precision, FMA
contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    config=helion.Config(block_sizes=[64, 64, 32], num_warps=4, num_stages=3, _triton_config_enable_fp_fusion=False),
)
def matmul_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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


def matmul_tn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = matmul_kernel(a.T, b)
    torch.cuda.synchronize()
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (a, b) = data.inputs
    data.check(bench(matmul_tn)(torch.as_tensor(a, device="cuda"), torch.as_tensor(b, device="cuda")).cpu().numpy())
