"""KernelBench level 1, problem 90 in MLX: the running product along each row, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def cumprod_rows(x: mx.array) -> mx.array:
    out = mx.cumprod(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(cumprod_rows)(mx.array(x))))
