"""Row softmax over rows of 393216 or 2500 columns in float32 with Helion: each row streams through 4096-column tiles,
carrying its running maximum and scaled sum, then a second pass writes the normalized values. Upstream softmax_two_pass
with fast_math left off, so exp and division are exact."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup


@helion.kernel(config=helion.Config(block_sizes=[4, 4096], num_warps=8, _triton_config_enable_fp_fusion=False))
def softmax_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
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
    out = softmax_kernel(x)
    torch.cuda.synchronize()
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
