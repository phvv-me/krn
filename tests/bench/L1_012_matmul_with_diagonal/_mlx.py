"""KernelBench level 1, problem 12 in MLX: diag(a) times B, each row of B scaled by its entry of a, as one broadcast
product (no diagonal matrix is built)."""

import mlx.core as mx
import numpy as np
from kbench import setup


def diag_matmul(a: mx.array, b: mx.array) -> mx.array:
    out = a[:, None] * b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(np.array(bench(diag_matmul)(mx.array(a), mx.array(b))))
