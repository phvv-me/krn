"""Special function folder E2 in MLX: expit as mx.sigmoid, one library call, queued with mx.async_eval."""

import mlx.core as mx
import numpy as np
from kbench import setup


def expit(x: mx.array) -> mx.array:
    out = mx.sigmoid(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(expit)(mx.array(x))))
