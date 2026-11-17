"""Elementary function folder E1 in MLX: expm1, one library call, evaluated before it returns."""

import mlx.core as mx
import numpy as np
from kbench import setup


def expm1(x: mx.array) -> mx.array:
    out = mx.expm1(x)
    mx.eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(expm1)(mx.array(x))))
