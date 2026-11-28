"""GPU MODE problem 2 in MLX: `mx.cumsum`."""

import mlx.core as mx
import numpy as np
from kbench import setup


def prefix_sum(x: mx.array) -> mx.array:
    out = mx.cumsum(x, axis=0)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(prefix_sum)(mx.array(x))))
