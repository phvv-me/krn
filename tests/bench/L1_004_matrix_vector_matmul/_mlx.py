"""KernelBench level 1, problem 4 in MLX: a matrix times a vector, the `@` operator, returned as a column."""

import mlx.core as mx
import numpy as np
from kbench import setup


def matvec(a: mx.array, x: mx.array) -> mx.array:
    out = (a @ x)[:, None]
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, x = data.inputs
    data.check(np.array(bench(matvec)(mx.array(a), mx.array(x))))
