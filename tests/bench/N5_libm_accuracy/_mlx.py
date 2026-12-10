"""Correctness folder N5 in MLX: the sine, `mx.sin`, checked against the float64 reference within the folder's
tolerance."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def sin(x: mx.array) -> mx.array:
    out = mx.sin(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(sin)(hold(x))))
