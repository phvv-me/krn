"""KernelBench level 1, problem 14 in MLX: the upper triangle of a matrix product, the product then `mx.triu`."""

import mlx.core as mx
import numpy as np
from kbench import setup


def triu_matmul(a: mx.array, b: mx.array) -> mx.array:
    out = mx.triu(a @ b)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(np.array(bench(triu_matmul)(mx.array(a), mx.array(b))))
