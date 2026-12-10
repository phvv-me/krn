"""GPU MODE problem 1 in MLX: the elementwise sum, one library call."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def vector_add(a: mx.array, b: mx.array) -> mx.array:
    out = a + b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(to_numpy(bench(vector_add)(hold(a), hold(b))))
