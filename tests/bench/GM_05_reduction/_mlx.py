"""GPU MODE problem 5 in MLX: `mx.sum` of the whole vector."""

import mlx.core as mx
import numpy as np
from kbench import setup


def total(x: mx.array) -> mx.array:
    out = mx.sum(x).reshape(1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(total)(mx.array(x))))
