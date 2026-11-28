"""Correctness folder M3 (bulk copy) in Helion: the integer parts copied tile by tile with the Config's
indexing="tensor_descriptor" (helion/runtime/config.py, revision v1.6.0), so the load and store of the tile loop of
examples/add.py lower to tl.make_tensor_descriptor: one TMA copy of each tile into shared memory, completed on an
mbarrier, and one back out. TMA is the descriptor-driven form of the folder's cp.async.bulk. Helion takes the
descriptor path only for tensors of two to five dimensions with static shapes and at least 16 bytes in every box
dimension, so the input is viewed as rows of 256 (one row a krn block) and a tile is 4 rows, four of the folder's
1024-byte tiles in one copy; with one row a tile Helion falls back to pointer loads. The integer parts are taken on
the host, as the krn version takes them. A fixed Config, no autotuning.

Helion's tensor_descriptor indexing reaches TMA through Triton, which lowers it only on compute capability 9.0 and
newer; below that the same code runs as ordinary loads and stores, with no refusal, so this row stands for the bulk
copy only on sm_90 and newer. The folder's mechanism is the descriptor-free cp.async.bulk; neither Triton nor Helion
exposes that one, so descriptor TMA stands in for it."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(
    static_shapes=True, config=helion.Config(block_sizes=[4, 256], num_warps=8, indexing="tensor_descriptor")
)
def copy(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_b, tile_t in hl.tile(x.size()):
        out[tile_b, tile_t] = x[tile_b, tile_t]
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (values,) = data.inputs
    x = hold(np.floor(values).astype(np.int32).reshape(-1, 256), "cuda")
    data.check(to_numpy(bench(copy)(x)).reshape(-1).astype(np.float64))
