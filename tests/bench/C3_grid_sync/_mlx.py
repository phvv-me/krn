"""Feature folder C3 in MLX: the int32 sum over blocks of x + 1 at each of 256 positions, given back to every block, as
a grid sync would: a reduction then a tile, since MLX has no grid sync."""

import mlx.core as mx
import numpy as np
from kbench import setup

THREADS = 256


def grid_sum(x: mx.array) -> mx.array:
    stored = (x + 1).reshape(-1, THREADS)
    out = mx.tile(mx.sum(stored, axis=0), (stored.shape[0],))
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (values,) = data.inputs
    x = mx.array(np.floor(values).astype(np.int32))
    data.check(np.array(bench(grid_sum)(x)).astype(np.float64))
