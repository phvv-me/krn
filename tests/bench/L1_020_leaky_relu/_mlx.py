"""KernelBench level 1, problem 20 in MLX: Leaky ReLU as the maximum of x and 0.01 x, as `mlx.nn` writes it, in one
compiled kernel."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _leaky_relu(x: mx.array) -> mx.array:
    return mx.maximum(0.01 * x, x)


def leaky_relu(x: mx.array) -> mx.array:
    out = _leaky_relu(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(leaky_relu)(mx.array(x))))
