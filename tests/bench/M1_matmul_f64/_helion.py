"""KernelBench level 1, problem 1 in float64, in Helion: the square product C = A @ B of float64 matrices.

The tiling of Helion's examples/matmul.py (revision v1.6.0) with float64 operands, accumulator and output, and the
dot written as a float64 multiply-accumulate loop: Helion 1.6.0 has no float64 dot (hl.dot refuses float64 operands,
and torch.addmm on float64 tiles lowers to a tl.dot with a float32 accumulator, which Triton rejects), so each K step
broadcasts a 32 by 8 tile of A against an 8 by 64 tile of B and sums over the 8. Output tiles of 32 by 64, the ragged
edges masked by the compiler; multiply-add contracted to FMA, as cuBLAS DGEMM does, a single rounding per step."""

import helion
import helion.language as hl
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[32, 64, 8], num_warps=4, num_stages=2, _triton_config_enable_fp_fusion=True),
)
def matmul_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float64, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float64)
        for tile_k in hl.tile(k):
            acc = acc + (a[tile_m, tile_k][:, :, None] * b[tile_k, tile_n][None, :, :]).sum(dim=1)
        out[tile_m, tile_n] = acc
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        raise NamedRefusal("unsupported: float64 matmul in Helion needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(matmul_kernel)(a, b)))
