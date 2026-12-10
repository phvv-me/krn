"""Correctness folder C4 (cluster and distributed shared memory) in Helion: each block row takes its partner's row
(row index xor one), gathered by a tensor index as in examples/embedding.py (revision v1.6.0). Helion has no cluster
launch or distributed shared memory, so the gather through global memory stands in for the dsmem.load between the two
blocks of a cluster. One block row of 128 items per tile, as the krn version's blocks; a fixed Config, no autotuning.
The integer parts are taken on the host."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.C4_cluster_dsmem.common import paired_words


@helion.kernel(config=helion.Config(block_sizes=[1, 128], num_warps=4))
def exchange(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_b, tile_t in hl.tile(x.size()):
        out[tile_b, tile_t] = x[tile_b.index ^ 1, tile_t]
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (values,) = data.inputs
    x = hold(paired_words(values), "cuda")
    data.check(to_numpy(bench(exchange)(x)).reshape(-1)[: values.size].astype(np.float64))
