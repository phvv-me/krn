"""Elementary function folder E1 in MLX: sin, one library call, queued with mx.async_eval."""

import mlx.core as mx
import numpy as np
from kbench import setup


def sin(x: mx.array) -> mx.array:
    out = mx.sin(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(sin)(mx.array(x))))
