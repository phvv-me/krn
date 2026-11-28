"""KernelBench level 1, problem 40 in CuPy: the two-pass layer norm over the three trailing axes in three passes, the
sample mean, the centered sum of squares fused into one reduction with cupy.fuse, and the fused normalizing write, so
no centered copy is stored and reread. A long sample is first reduced in 256 tiles and the tile sums joined, so a few
long samples still spread over the device (CUB's segmented reduction gives each segment one block). Nothing in the
call synchronizes: CuPy queues on the primary context, whose synchronize the harness calls."""

import cupy as cp
import numpy as np
import pytest
from kbench import setup

TILES = 256
SPLIT_FROM = 65536  # the shortest sample reduced in tiles


@cp.fuse()
def _centered_squares(x, mean):
    d = x - mean
    return cp.sum(d * d, axis=-1)


@cp.fuse()
def _normalize(x, mean, variance):
    return (x - mean) / cp.sqrt(variance + 1e-5)


def _mean(partials: cp.ndarray, n: int) -> cp.ndarray:
    """The (samples, tiles) partial sums joined and divided by n, shaped (samples, 1, 1) to broadcast over the tiles."""
    whole = partials if partials.shape[1] == 1 else partials.sum(axis=1, keepdims=True)
    return whole[:, :, None] / n


def layer_norm(x: cp.ndarray) -> cp.ndarray:
    batch, n = x.shape[0], x.size // x.shape[0]
    tiles = x.reshape(batch, int(np.gcd(n, TILES)) if n >= SPLIT_FROM else 1, -1)
    mean = _mean(tiles.sum(axis=2), n)
    return _normalize(tiles, mean, _mean(_centered_squares(tiles, mean), n)).reshape(x.shape)


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(layer_norm)(cp.asarray(x))))
