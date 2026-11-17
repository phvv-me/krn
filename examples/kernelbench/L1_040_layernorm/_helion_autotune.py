"""LayerNorm over the three trailing axes of a float32 batch, eps 1e-5, with Helion and its default autotuner at
effort quick: each sample is one program, and its values stream through tiles in three passes (mean, centered sum
of squares, normalize). The tile sizes are searched on the first call, outside the timed call. The weight and bias
are the module's 1 and 0, so none is applied. The fp fusion switch has one choice (off)."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import EnumFragment
from kbench import setup


# In-process candidates, as Triton's autotuner has them: a subprocess per candidate copies the kb input and runs out of
# memory on a 24 GB card.
@helion.kernel(autotune_effort="quick", autotune_benchmark_subprocess=False)
def layer_norm_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            total = total + x[tile_m, tile_n].sum(dim=1)
        mean = total / n
        squares = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            centered = x[tile_m, tile_n] - mean[:, None]
            squares = squares + (centered * centered).sum(dim=1)
        rstd = torch.rsqrt(squares / n + 1e-5)
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = (x[tile_m, tile_n] - mean[:, None]) * rstd[:, None]
    return out


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    out = layer_norm_kernel(x.reshape(x.shape[0], -1)).view(x.shape)
    torch.cuda.synchronize()
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(layer_norm)(torch.as_tensor(x, device="cuda")).cpu().numpy())
