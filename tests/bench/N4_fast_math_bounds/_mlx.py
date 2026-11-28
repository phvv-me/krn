"""Correctness folder N4 in MLX: the reciprocal square root, `mx.rsqrt`, Metal's rsqrt on the Apple GPU, checked against
the float64 reference within the folder's tolerance."""

import mlx.core as mx
import numpy as np
from kbench import setup


def rsqrt(x: mx.array) -> mx.array:
    out = mx.rsqrt(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(rsqrt)(mx.array(x))))
