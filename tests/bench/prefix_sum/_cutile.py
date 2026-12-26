"""KernelBench level 1, problem 89 in cuTile: the cumulative sum of each row of 32768 values, one row per block.
The row is walked in TILE-wide chunks: ct.cumsum scans each chunk, the total of the earlier chunks is added,
and the chunk's own sum becomes the carry. Zero padding leaves the prefix of the valid values alone. The tile is as
wide as the row up to TILE, so a short row is not padded past its next power of two; 1024, 2048 and 4096 run alike at
mid on the RTX 3090 (1302 to 1295 us)."""

import cuda.tile as ct
import pytest
import torch
from kbench import setup

TILE = 1024


@ct.kernel
def cumsum_kernel(x, y, tile: ct.Constant[int]):
    bid = ct.bid(0)
    carry = ct.zeros((1, 1), dtype=ct.float32)
    for c in range(ct.num_tiles(x, axis=1, shape=(1, tile))):
        v = ct.load(x, index=(bid, c), shape=(1, tile), padding_mode=ct.PaddingMode.ZERO)
        ct.store(y, index=(bid, c), tile=ct.cumsum(v, axis=1) + carry)
        carry = carry + ct.sum(v, axis=1, keepdims=True)


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    tile = min(TILE, 1 << (x.shape[1] - 1).bit_length())
    ct.launch(torch.cuda.current_stream(), (x.shape[0],), cumsum_kernel, (x, y, tile))
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(cumsum_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
