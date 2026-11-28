"""KernelBench level 1, problem 38 in MLX: each row divided by the mean of its absolute values."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _l1_norm(x: mx.array) -> mx.array:
    return x / mx.mean(mx.abs(x), axis=1, keepdims=True)


def l1_norm(x: mx.array) -> mx.array:
    out = _l1_norm(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(l1_norm)(mx.array(x))))
