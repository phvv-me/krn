"""KernelBench level 1, problem 51 in MLX: the index of the maximum over dimension 1, one library call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def argmax_dim1(x: mx.array) -> mx.array:
    out = mx.argmax(x, axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(argmax_dim1)(mx.array(x))))
