"""KernelBench level 1, problem 89 in MLX: the inclusive prefix sum along each row, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def cumsum(x: mx.array) -> mx.array:
    out = mx.cumsum(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(cumsum)(mx.array(x))))
