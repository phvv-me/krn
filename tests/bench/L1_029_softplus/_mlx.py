"""KernelBench level 1, problem 29 in MLX: softplus of each element, `mlx.nn.softplus` (log(1 + e^x) by logaddexp)."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from kbench import setup


def softplus(x: mx.array) -> mx.array:
    out = nn.softplus(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(softplus)(mx.array(x))))
