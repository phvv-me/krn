"""KernelBench level 1, problem 88 in MLX: MinGPT's tanh GELU, which is mlx.nn.gelu_approx (the same formula)."""

import mlx.core as mx
import mlx.nn as nn
from kbench import setup
from kbench.mlx import hold, to_numpy


def new_gelu(x: mx.array) -> mx.array:
    out = nn.gelu_approx(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(new_gelu)(hold(x))))
