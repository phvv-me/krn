"""KernelBench level 1, problem 23 in CuPy: the row softmax in three passes, the row maximum, the sum of exp(x - max)
fused into one reduction with cupy.fuse, and the fused normalizing write, so no exponential is stored and reread. A long
row is first reduced in 256 tiles and the tile results joined, so a few long rows still spread over the device (CUB's
segmented reduction gives each segment one block). Nothing in the call synchronizes: CuPy queues on the primary
context, whose synchronize the harness calls."""

import cupy as cp
import numpy as np
import pytest
from kbench import setup

TILES = 256
SPLIT_FROM = 65536  # the shortest row reduced in tiles


@cp.fuse()
def _exp_sum(x, peak):
    return cp.sum(cp.exp(x - peak), axis=-1)


@cp.fuse()
def _normalize(x, peak, total):
    return cp.exp(x - peak) / total


def _join(partials: cp.ndarray, reduce) -> cp.ndarray:
    """The (rows, tiles) partials joined into one value per row, shaped (rows, 1, 1) to broadcast over the tiles."""
    whole = partials if partials.shape[1] == 1 else reduce(partials, axis=1, keepdims=True)
    return whole[:, :, None]


def softmax_rows(x: cp.ndarray) -> cp.ndarray:
    rows, n = x.shape
    tiles = x.reshape(rows, int(np.gcd(n, TILES)) if n >= SPLIT_FROM else 1, -1)
    peak = _join(tiles.max(axis=2), cp.max)
    total = _join(_exp_sum(tiles, peak), cp.sum)
    return _normalize(tiles, peak, total).reshape(rows, n)


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(softmax_rows)(cp.asarray(x))))
