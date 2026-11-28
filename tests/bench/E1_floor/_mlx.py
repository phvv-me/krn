"""Elementary function folder E1 in MLX: floor, one library call, queued with mx.async_eval."""

import mlx.core as mx
import numpy as np
from kbench import setup


def floor(x: mx.array) -> mx.array:
    out = mx.floor(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(floor)(mx.array(x))))
