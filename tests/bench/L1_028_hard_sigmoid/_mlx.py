"""KernelBench level 1, problem 28 in MLX: the hard sigmoid, x / 6 + 1 / 2 clipped to [0, 1], as torch defines it
(`mlx.nn` has no hard sigmoid)."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _hard_sigmoid(x: mx.array) -> mx.array:
    return mx.clip(x / 6.0 + 0.5, 0.0, 1.0)


def hard_sigmoid(x: mx.array) -> mx.array:
    out = _hard_sigmoid(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(hard_sigmoid)(mx.array(x))))
