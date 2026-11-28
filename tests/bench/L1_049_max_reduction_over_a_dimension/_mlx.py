"""KernelBench level 1, problem 49 in MLX: the maximum over dimension 1, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def max_dim1(x: mx.array) -> mx.array:
    out = mx.max(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(max_dim1)(mx.array(x))))
