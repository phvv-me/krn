"""Elementary function folder E1 in MLX: log2, one library call, queued with mx.async_eval."""

import mlx.core as mx
import numpy as np
from kbench import setup


def log2(x: mx.array) -> mx.array:
    out = mx.log2(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(log2)(mx.array(x))))
