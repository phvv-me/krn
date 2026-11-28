"""KernelBench level 1, problem 31 in MLX: ELU with alpha 1, `mlx.nn.elu`."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from kbench import setup


def elu(x: mx.array) -> mx.array:
    out = nn.elu(x, alpha=1.0)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(elu)(mx.array(x))))
