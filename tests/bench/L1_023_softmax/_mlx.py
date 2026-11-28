"""KernelBench level 1, problem 23 in MLX: the softmax over each row, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def softmax(x: mx.array) -> mx.array:
    out = mx.softmax(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(softmax)(mx.array(x))))
