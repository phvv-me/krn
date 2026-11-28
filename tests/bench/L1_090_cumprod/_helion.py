"""KernelBench level 1, problem 90 in Helion: the cumulative product along each row.

L1_089's Helion row scan with a product: rows in tiles of 4, columns in 1024-column tiles, each tile's prefix from
torch.cumprod (lowered to hl.cumprod, helion/language/scan_ops.py, revision v1.6.0) times the running product of the
tiles before it, the carry pattern of examples/softmax.py; a fixed Config, FMA contraction off, float32 throughout. Only
the last tile of a row can be ragged, and the product it carries on is never read."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[4, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def cumprod_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.full([tile_m], 1.0, dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            out[tile_m, tile_n] = torch.cumprod(values, dim=1) * carry[:, None]
            carry = carry * torch.prod(values, dim=1)
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(cumprod_kernel)(hold(x, "cuda"))))
