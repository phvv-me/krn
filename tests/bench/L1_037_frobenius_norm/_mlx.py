"""KernelBench level 1, problem 37 in MLX: the whole tensor divided by its Frobenius norm."""

import mlx.core as mx
import numpy as np
from kbench import setup


def frobenius_normalize(x: mx.array) -> mx.array:
    out = x / mx.sqrt(mx.sum(x * x))
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(frobenius_normalize)(mx.array(x))))
