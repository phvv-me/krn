"""KernelBench level 1, problem 47 in MLX: the sum over axis 1, kept as an axis of length one."""

import mlx.core as mx
import numpy as np
from kbench import setup


def sum_dim1(x: mx.array) -> mx.array:
    out = mx.sum(x, axis=1, keepdims=True)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(sum_dim1)(mx.array(x))))
