"""KernelBench level 1, problem 32 in MLX: hardtanh, x clipped to [-1, 1], `mlx.nn.hard_tanh`."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from kbench import setup


def hardtanh(x: mx.array) -> mx.array:
    out = nn.hard_tanh(x, min_val=-1.0, max_val=1.0)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(hardtanh)(mx.array(x))))
