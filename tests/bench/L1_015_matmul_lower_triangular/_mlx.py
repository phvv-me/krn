"""KernelBench level 1, problem 15 in MLX: the lower triangle of a matrix product, the product then `mx.tril`."""

import mlx.core as mx
import numpy as np
from kbench import setup


def tril_matmul(a: mx.array, b: mx.array) -> mx.array:
    out = mx.tril(a @ b)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(np.array(bench(tril_matmul)(mx.array(a), mx.array(b))))
