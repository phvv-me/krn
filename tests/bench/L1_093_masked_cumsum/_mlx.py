"""KernelBench level 1, problem 93 in MLX: the running sum along each row of the values the mask keeps (mask at least
one half)."""

import mlx.core as mx
import numpy as np
from kbench import setup


def masked_cumsum(x: mx.array, mask: mx.array) -> mx.array:
    out = mx.cumsum(mx.where(mask >= 0.5, x, 0.0), axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, mask = (mx.array(v) for v in data.inputs)
    data.check(np.array(bench(masked_cumsum)(x, mask)))
