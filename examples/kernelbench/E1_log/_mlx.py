"""Elementary function folder E1 in MLX: log, one library call, evaluated before it returns."""

import mlx.core as mx
import numpy as np
from kbench import setup


def log(x: mx.array) -> mx.array:
    out = mx.log(x)
    mx.eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(log)(mx.array(x))))
