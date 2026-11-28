"""KernelBench level 1, problem 39 in MLX: each row divided by its Euclidean norm."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _l2_norm(x: mx.array) -> mx.array:
    return x / mx.sqrt(mx.sum(x * x, axis=1, keepdims=True))


def l2_norm(x: mx.array) -> mx.array:
    out = _l2_norm(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(l2_norm)(mx.array(x))))
