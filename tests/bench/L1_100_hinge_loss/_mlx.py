"""KernelBench level 1, problem 100 in MLX: the mean hinge loss, max(1 - p t, 0) over every element."""

import mlx.core as mx
import numpy as np
from kbench import setup


def hinge(predictions: mx.array, targets: mx.array) -> mx.array:
    out = mx.mean(mx.maximum(1.0 - predictions * targets, 0.0)).reshape(1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    predictions, targets = (mx.array(x) for x in data.inputs)
    data.check(np.array(bench(hinge)(predictions, targets)))
