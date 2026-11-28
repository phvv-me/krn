"""Elementary function folder E1 in MLX: exp, one library call, queued with mx.async_eval."""

import mlx.core as mx
import numpy as np
from kbench import setup


def exp(x: mx.array) -> mx.array:
    out = mx.exp(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(exp)(mx.array(x))))
