"""Correctness folder M3 (bulk copy) in Helion: the integer parts copied tile by tile with the Config's
indexing="tensor_descriptor" (helion/runtime/config.py, revision v1.6.0), so the load and store of the tile loop of
examples/add.py lower to tl.make_tensor_descriptor: one TMA copy of each tile into shared memory, completed on an
mbarrier, and one back out. TMA is the descriptor-driven form of the folder's cp.async.bulk. Helion takes the
descriptor path only for tensors of two to five dimensions with static shapes and at least 16 bytes in every box
dimension, so the input is viewed as rows of 256 (one row a krn block) and a tile is 4 rows, four of the folder's
1024-byte tiles in one copy; with one row a tile Helion falls back to pointer loads. The integer parts are taken on
the host. A fixed Config, no autotuning.

Helion's tensor_descriptor indexing reaches TMA through Triton, which lowers it only on compute capability 9.0 and
newer. The benchmark checks the device before preparing inputs. This comparison uses descriptor TMA.
The KRN implementation uses descriptor-free cp.async.bulk."""

import helion
import helion.language as hl
import numpy as np
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.M3_bulk_copy_tma.common import DESCRIPTOR_TILE, descriptor_words, require_tma


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=list(DESCRIPTOR_TILE), num_warps=8, indexing="tensor_descriptor"),
)
def copy(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_b, tile_t in hl.tile(x.size()):
        out[tile_b, tile_t] = x[tile_b, tile_t]
    return out


@setup
def check(data, bench):
    require_tma()
    (values,) = data.inputs
    x = hold(descriptor_words(values), "cuda")
    data.check(to_numpy(bench(copy)(x)).reshape(-1)[: values.size].astype(np.float64))
