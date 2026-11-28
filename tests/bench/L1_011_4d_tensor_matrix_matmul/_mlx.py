"""KernelBench level 1, problem 11 in MLX: a 4D tensor times a matrix on its last axis (einsum bijl,lk->bijk), the `@`
operator broadcast over the three leading axes."""

import mlx.core as mx
import numpy as np
from kbench import setup


def tensor_matmul(a: mx.array, b: mx.array) -> mx.array:
    out = a @ b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(np.array(bench(tensor_matmul)(mx.array(a), mx.array(b))))
