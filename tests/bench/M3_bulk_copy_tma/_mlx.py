"""Feature folder M3 in MLX: a device copy of int32 values, an integer copy that keeps every bit, which stands in for
the folder's bulk copy of each block's tile into shared memory, since MLX exposes none. The integer parts are taken
on the host, as the krn version takes them."""

import mlx.core as mx
import numpy as np
from kbench import setup


def copy(x: mx.array) -> mx.array:
    out = x + 0
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (values,) = data.inputs
    x = mx.array(np.floor(values).astype(np.int32).reshape(-1))
    data.check(np.array(bench(copy)(x)).astype(np.float64))
