"""KernelBench level 1, problem 19 in MLX: ReLU as the maximum with zero, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def relu(x: mx.array) -> mx.array:
    out = mx.maximum(x, 0.0)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(relu)(mx.array(x))))
