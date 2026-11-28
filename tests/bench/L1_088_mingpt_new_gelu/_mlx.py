"""KernelBench level 1, problem 88 in MLX: MinGPT's tanh GELU, which is mlx.nn.gelu_approx (the same formula)."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from kbench import setup


def new_gelu(x: mx.array) -> mx.array:
    out = nn.gelu_approx(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(new_gelu)(mx.array(x))))
