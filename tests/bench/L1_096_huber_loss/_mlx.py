"""KernelBench level 1, problem 96 in MLX: the smooth L1 loss with beta 1, half the squared difference below 1 and the
absolute difference less one half above, averaged over every element."""

import mlx.core as mx
import numpy as np
from kbench import setup


def huber(predictions: mx.array, targets: mx.array) -> mx.array:
    diff = mx.abs(predictions - targets)
    out = mx.mean(mx.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)).reshape(1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    predictions, targets = (mx.array(v) for v in data.inputs)
    data.check(np.array(bench(huber)(predictions, targets)))
