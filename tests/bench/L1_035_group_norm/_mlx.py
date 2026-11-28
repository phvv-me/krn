"""KernelBench level 1, problem 35 in MLX: group normalization with 8 groups and no affine weights, each sample's group
of channels normalized by its mean and biased variance."""

import mlx.core as mx
import numpy as np
from kbench import setup

GROUPS = 8


def group_norm(x: mx.array) -> mx.array:
    grouped = x.reshape(x.shape[0], GROUPS, -1)
    mean = mx.mean(grouped, axis=2, keepdims=True)
    var = mx.var(grouped, axis=2, keepdims=True)
    out = ((grouped - mean) * mx.rsqrt(var + 1e-5)).reshape(x.shape)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(group_norm)(mx.array(x))))
