"""KernelBench level 1, problem 52 in MLX: the index of the minimum over dimension 1, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def argmin_dim1(x: mx.array) -> mx.array:
    out = mx.argmin(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(argmin_dim1)(mx.array(x))))
