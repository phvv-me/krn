"""Special function folder E2 in MLX: erfinv, one library call, evaluated before it returns."""

import mlx.core as mx
import numpy as np
from kbench import setup


def erfinv(x: mx.array) -> mx.array:
    out = mx.erfinv(x)
    mx.eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(erfinv)(mx.array(x))))
