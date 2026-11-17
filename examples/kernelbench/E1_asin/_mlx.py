"""Elementary function folder E1 in MLX: arcsin, one library call, evaluated before it returns."""

import mlx.core as mx
import numpy as np
from kbench import setup


def asin(x: mx.array) -> mx.array:
    out = mx.arcsin(x)
    mx.eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(asin)(mx.array(x))))
