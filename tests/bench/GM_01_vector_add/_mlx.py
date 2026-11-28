"""GPU MODE problem 1 in MLX: the elementwise sum, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def vector_add(a: mx.array, b: mx.array) -> mx.array:
    out = a + b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(np.array(bench(vector_add)(mx.array(a), mx.array(b))))
