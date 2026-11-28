"""GPU MODE problem 7 in MLX: the transpose of a matrix, materialized by `mx.contiguous` as torch's `.contiguous()`
does."""

import mlx.core as mx
import numpy as np
from kbench import setup


def transpose(x: mx.array) -> mx.array:
    out = mx.contiguous(x.T)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(transpose)(mx.array(x))))
