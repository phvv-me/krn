"""KernelBench level 1, problem 34 in MLX: instance normalization, each sample's channel normalized by its own mean and
biased variance over the spatial axes."""

import mlx.core as mx
import numpy as np
from kbench import setup


def instance_norm(x: mx.array) -> mx.array:
    axes = tuple(range(2, x.ndim))
    mean = mx.mean(x, axis=axes, keepdims=True)
    var = mx.var(x, axis=axes, keepdims=True)
    out = (x - mean) * mx.rsqrt(var + 1e-5)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(instance_norm)(mx.array(x))))
