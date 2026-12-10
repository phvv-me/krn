"""Correctness folder C3 (grid sync) in Helion: every item stores its integer part plus one, hl.barrier() orders the
stores of all programs before any read, then each block row sums what every block stored at each position. hl.barrier
(helion/language/barrier.py, revision v1.6.0) is Helion's grid-wide barrier between top-level loops, which makes the
kernel persistent, in the two-phase form of examples/split_k_barrier.py. One block row of 256 items per tile, as the
krn version's blocks; a fixed Config, no autotuning. The integer inputs are prepared on the host."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.C3_grid_sync.common import padded_words

THREADS = 256


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[1, 256, 1, 256], num_warps=8, pid_type="persistent_blocked"),
)
def grid_sum(x: torch.Tensor) -> torch.Tensor:
    blocks, threads = x.size()
    stored = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile_b, tile_t in hl.tile([blocks, threads]):
        stored[tile_b, tile_t] = x[tile_b, tile_t] + 1
    hl.barrier()
    for tile_b, tile_t in hl.tile([blocks, threads]):
        out[tile_b, tile_t] = stored[:, tile_t].sum(dim=0)[None, :]
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (values,) = data.inputs
    x = hold(padded_words(values).reshape(-1, THREADS), "cuda")
    data.check(to_numpy(bench(grid_sum)(x)).reshape(-1).astype(np.float64)[: values.size])
