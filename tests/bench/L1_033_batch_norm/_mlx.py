"""KernelBench level 1, problem 33 in MLX: batch normalization in training mode with no affine weights, each channel
normalized by its mean and biased variance over the batch and spatial axes."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _batch_norm(x: mx.array) -> mx.array:
    axes = (0, *range(2, x.ndim))
    mean = mx.mean(x, axis=axes, keepdims=True)
    return (x - mean) * mx.rsqrt(mx.var(x, axis=axes, keepdims=True) + 1e-5)


def batch_norm(x: mx.array) -> mx.array:
    out = _batch_norm(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(batch_norm)(mx.array(x))))
