"""Square product C = A @ B in float32 with Helion and its default autotuner at effort quick: the output tiles, K
steps, warps and pipeline depth are searched on the first call, outside the timed call. torch.addmm lowers to a
Triton dot at IEEE precision, and the fp fusion switch is registered with one choice, so the search cannot turn FMA
contraction on."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import EnumFragment
from kbench import setup


# In-process candidates, as Triton's autotuner has them: a subprocess per candidate copies the kb input and runs out of
# memory on a 24 GB card.
@helion.kernel(static_shapes=True, dot_precision="ieee", autotune_effort="quick", autotune_benchmark_subprocess=False)
def matmul_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = matmul_kernel(a, b)
    torch.cuda.synchronize()
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (a, b) = data.inputs
    data.check(bench(matmul)(torch.as_tensor(a, device="cuda"), torch.as_tensor(b, device="cuda")).cpu().numpy())
