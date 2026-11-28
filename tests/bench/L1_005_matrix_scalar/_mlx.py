"""KernelBench level 1, problem 5 in MLX: A * 3.14, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def matrix_scalar(a: mx.array) -> mx.array:
    out = a * 3.14
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (a,) = data.inputs
    data.check(np.array(bench(matrix_scalar)(mx.array(a))))
