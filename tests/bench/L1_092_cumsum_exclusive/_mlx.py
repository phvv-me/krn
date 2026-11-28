"""KernelBench level 1, problem 92 in MLX: the exclusive running sum along each row, `mx.cumsum` not inclusive."""

import mlx.core as mx
import numpy as np
from kbench import setup


def cumsum_exclusive(x: mx.array) -> mx.array:
    out = mx.cumsum(x, axis=1, inclusive=False)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(cumsum_exclusive)(mx.array(x))))
