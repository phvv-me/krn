"""KernelBench level 1, problem 91 in Helion: the reverse cumulative sum along each row.

L1_089's Helion row scan walked from the end of the row: rows in tiles of 4, columns in 1024-column tiles whose column
indices are mirrored (column n - 1 - j for tile index j), so the tiles run from the last column back and each reads its
columns last first. The mirrored index goes negative on the ragged lanes of the last tile, so its load and store are
masked explicitly (hl.load and hl.store with extra_mask), the masked lanes loading zero. Each tile's prefix comes from
torch.cumsum (lowered to hl.cumsum, helion/language/scan_ops.py, revision v1.6.0) plus the running sum of the tiles
after it, the carry pattern of examples/softmax.py; a fixed Config, FMA contraction off, float32 throughout."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[4, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def cumsum_reverse_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            cols = n - 1 - tile_n.index
            inside = (cols >= 0)[None, :]
            values = hl.load(x, [tile_m, cols], extra_mask=inside)
            hl.store(out, [tile_m, cols], torch.cumsum(values, dim=1) + carry[:, None], extra_mask=inside)
            carry = carry + values.sum(dim=1)
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(cumsum_reverse_kernel)(hold(x, "cuda"))))
