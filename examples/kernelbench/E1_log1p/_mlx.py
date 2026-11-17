"""Elementary function folder E1 in MLX: log1p, one library call, evaluated before it returns."""

import mlx.core as mx
import numpy as np
from kbench import setup


def log1p(x: mx.array) -> mx.array:
    out = mx.log1p(x)
    mx.eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(log1p)(mx.array(x))))
