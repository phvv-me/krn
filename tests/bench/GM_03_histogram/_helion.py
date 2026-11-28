"""GPU MODE problem 3 in Helion: the counts of 256 byte codes. Each program owns SPAN codes and all 256 bins
(`hl.tile` over the groups and the bins); it walks its codes in tiles, adds each tile's one-hot match against the bin
indices into a block-local histogram, then adds its counts into the global counts with one `hl.atomic_add` per bin,
never one per element. Helion v1.6.0 lowers no histogram op and has no histogram example; the kernel shape follows
examples/sum.py (revision v1.6.0), a tiled reduction. SPAN 2048, code tiles of 128 and 2 warps are the fastest of
SPAN 1024 to 16384, tiles of 16 to 512 and 2, 4 or 8 warps at 2^24 codes on the RTX 4090 (ties within 1% to the
smaller span); one atomic add per code, the plain alternative, took 3.6 ms there."""

import helion
import helion.language as hl
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

SPAN = 2048


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[1, 256, 128], num_warps=2))
def histogram(codes: torch.Tensor) -> torch.Tensor:
    n = codes.size(0)
    counts = torch.zeros([256], dtype=torch.int32, device=codes.device)
    for tile_g, tile_b in hl.tile([(n + SPAN - 1) // SPAN, 256]):
        hist = hl.zeros([tile_b], dtype=torch.int64)
        for tile_n in hl.tile(tile_g.begin * SPAN, min(tile_g.begin * SPAN + SPAN, n)):
            hist = hist + (codes[tile_n].to(torch.int32)[:, None] == tile_b.index[None, :]).sum(0)
        hl.atomic_add(counts, [tile_b], hist.to(torch.int32))
    return counts


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(histogram)(hold(codes, "cuda"))))
