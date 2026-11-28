"""KernelBench level 1, problem 30 in MLX: softsign, x / (1 + |x|), `mlx.nn.softsign`."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from kbench import setup


def softsign(x: mx.array) -> mx.array:
    out = nn.softsign(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(softsign)(mx.array(x))))
