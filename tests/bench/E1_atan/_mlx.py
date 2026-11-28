"""Elementary function folder E1 in MLX: arctan, one library call, queued with mx.async_eval."""

import mlx.core as mx
import numpy as np
from kbench import setup


def atan(x: mx.array) -> mx.array:
    out = mx.arctan(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(atan)(mx.array(x))))
