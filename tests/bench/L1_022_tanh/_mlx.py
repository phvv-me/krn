"""KernelBench level 1, problem 22 in MLX: tanh of each element, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def tanh(x: mx.array) -> mx.array:
    out = mx.tanh(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(tanh)(mx.array(x))))
