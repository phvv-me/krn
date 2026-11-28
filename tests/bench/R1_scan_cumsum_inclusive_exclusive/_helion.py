"""Correctness folder R1 in Helion: the inclusive and exclusive int32 cumulative sums, which wrap.

L1_089's Helion row scan over the one int32 vector viewed as a single row: 4096-column tiles with eight warps, each
tile's prefix from torch.cumsum (lowered to hl.cumsum, helion/language/scan_ops.py, revision v1.6.0) plus the running
sum of the tiles before it, the carry pattern of examples/softmax.py, the inclusive and the exclusive sum (the inclusive
sum less the element) written side by side; int32 throughout, whose adds wrap as two's complement as the reference's
do."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

MULTIPLIER = np.uint64(2654435761)


@helion.kernel(config=helion.Config(block_sizes=[1, 4096], num_warps=8))
def cumsums_kernel(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, n, 2], dtype=torch.int32, device=x.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.zeros([tile_m], dtype=torch.int32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            inclusive = (torch.cumsum(values, dim=1) + carry[:, None]).to(torch.int32)
            out[tile_m, tile_n, 0] = inclusive
            out[tile_m, tile_n, 1] = inclusive - values
            carry = (carry + values.sum(dim=1)).to(torch.int32)
    return out


def cumsums(x: torch.Tensor) -> torch.Tensor:
    return cumsums_kernel(x.view(1, -1)).view(-1, 2)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    values = ((codes.astype(np.uint64) * MULTIPLIER) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    data.check(to_numpy(bench(cumsums)(hold(values, "cuda"))).astype(np.float64))
