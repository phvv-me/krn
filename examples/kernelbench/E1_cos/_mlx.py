"""Elementary function folder E1 in MLX: cos, one library call, evaluated before it returns."""

import mlx.core as mx
import numpy as np
from kbench import setup


def cos(x: mx.array) -> mx.array:
    out = mx.cos(x)
    mx.eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(cos)(mx.array(x))))
