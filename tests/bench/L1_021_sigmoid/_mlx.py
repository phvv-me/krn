"""KernelBench level 1, problem 21 in MLX: the logistic sigmoid of each element, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def sigmoid(x: mx.array) -> mx.array:
    out = mx.sigmoid(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(sigmoid)(mx.array(x))))
