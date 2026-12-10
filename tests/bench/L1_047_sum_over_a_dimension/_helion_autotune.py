"""Sum over the middle axis of a (batch, dim1, dim2) tensor, kept as an axis of length one, with Helion and its
default autotuner at effort quick: each program owns one batch row and a tile of columns, and folds dim1 in
tiles into a float32 accumulator. The tile sizes are searched on the first call, outside the timed call. The fp
fusion switch has one choice."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import EnumFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


# In-process candidates, as Triton's autotuner has them: a subprocess per candidate copies the kb input and runs out of
# memory on a 24 GB card.
@helion.kernel(autotune_effort="quick", autotune_benchmark_subprocess=False)
def sum_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
    b, k, n = x.size()
    out = torch.empty([b, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        acc = hl.zeros([tile_b, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + x[tile_b, tile_k, tile_n].sum(dim=1)
        out[tile_b, tile_n] = acc
    return out


def sum_over_dim1(x: torch.Tensor) -> torch.Tensor:
    out = sum_kernel(x).unsqueeze(1)
    torch.cuda.synchronize()
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(sum_over_dim1)(hold(x, "cuda"))))
