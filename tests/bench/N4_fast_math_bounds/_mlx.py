"""Correctness folder N4 in MLX: the reciprocal square root, `mx.rsqrt`, Metal's rsqrt on the Apple GPU, checked against
the float64 reference within the folder's tolerance."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def rsqrt(x: mx.array) -> mx.array:
    out = mx.rsqrt(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(rsqrt)(hold(x))))
