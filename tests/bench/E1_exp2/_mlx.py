"""Elementary function folder E1 in MLX: exp2 as mx.power(2, x), since MLX has no exp2, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def exp2(x: mx.array) -> mx.array:
    out = mx.power(mx.array(2.0, dtype=x.dtype), x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(exp2)(mx.array(x))))
