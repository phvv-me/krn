"""KernelBench level 1, problem 26 in MLX: the exact erf GELU from mlx.nn, which MLX compiles."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from kbench import setup


def gelu(x: mx.array) -> mx.array:
    out = nn.gelu(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(gelu)(mx.array(x))))
