"""KernelBench level 1, problem 26 in MLX: the exact erf GELU from mlx.nn, which MLX compiles."""

import mlx.core as mx
import mlx.nn as nn
from kbench import setup
from kbench.mlx import hold, to_numpy


def gelu(x: mx.array) -> mx.array:
    out = nn.gelu(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(gelu)(hold(x))))
