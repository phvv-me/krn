"""Feature folder R1 in MLX: the inclusive and exclusive int32 running sums of hashed codes, which wrap as two's
complement does, stacked as two columns. The hash is applied outside the timed call, as the torch version does."""

import mlx.core as mx
import numpy as np
from kbench import setup

MULTIPLIER = np.uint64(2654435761)


def cumsums(x: mx.array) -> mx.array:
    inclusive = mx.cumsum(x, axis=0)
    out = mx.stack((inclusive, inclusive - x), axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    values = ((codes.astype(np.uint64) * MULTIPLIER) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    data.check(np.array(bench(cumsums)(mx.array(values))).astype(np.float64))
