"""KernelBench level 1, problem 25 in MLX: swish, x times its sigmoid, as `mlx.nn.silu` writes it."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from kbench import setup


def swish(x: mx.array) -> mx.array:
    out = nn.silu(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(swish)(mx.array(x))))
