"""KernelBench level 1, problem 94 in MLX: the mean squared error over every element."""

import mlx.core as mx
import numpy as np
from kbench import setup


def mse(predictions: mx.array, targets: mx.array) -> mx.array:
    out = mx.mean(mx.square(predictions - targets)).reshape(1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    predictions, targets = (mx.array(v) for v in data.inputs)
    data.check(np.array(bench(mse)(predictions, targets)))
