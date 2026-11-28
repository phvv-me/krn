"""KernelBench level 1, problem 8 in MLX: one matrix product of irregular shapes, the `@` operator on the GPU."""

import mlx.core as mx
import numpy as np
from kbench import setup


def matmul(a: mx.array, b: mx.array) -> mx.array:
    out = a @ b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(np.array(bench(matmul)(mx.array(a), mx.array(b))))
