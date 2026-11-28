"""Row softmax in float32 with Helion and its default autotuner at effort quick. A row of at most ROW_MAX columns is
loaded whole and held in registers, upstream examples/softmax.py (softmax); a longer row, such as the 393216 columns of
mid and kb, streams through column tiles, carrying its running maximum and scaled sum, then a second pass writes the
normalized values, upstream softmax_two_pass. The tile sizes are searched on the first call, outside the timed call.
fast_math is left off, so exp and division are exact; the fp fusion switch has one choice (off)."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import EnumFragment
from kbench import setup

ROW_MAX = 4096


# In-process candidates, as Triton's autotuner has them: a subprocess per candidate copies the kb input and runs out of
# memory on a 24 GB card.
@helion.kernel(autotune_effort="quick", autotune_benchmark_subprocess=False)
def softmax_row_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        values = x[tile_m, :]
        e = torch.exp(values - torch.amax(values, dim=1)[:, None])
        out[tile_m, :] = e / e.sum(dim=1)[:, None]
    return out


@helion.kernel(autotune_effort="quick", autotune_benchmark_subprocess=False)
def softmax_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        di = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            mi_next = torch.maximum(mi, torch.amax(values, dim=1))
            di = di * torch.exp(mi - mi_next) + torch.exp(values - mi_next[:, None]).sum(dim=1)
            mi = mi_next
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = torch.exp(x[tile_m, tile_n] - mi[:, None]) / di[:, None]
    return out


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    return softmax_row_kernel(x) if x.shape[1] <= ROW_MAX else softmax_kernel(x)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
