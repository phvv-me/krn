"""KernelBench level 1, problem 27 in MLX: SELU of each element, `mlx.nn.selu`."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from kbench import setup


def selu(x: mx.array) -> mx.array:
    out = nn.selu(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(selu)(mx.array(x))))
