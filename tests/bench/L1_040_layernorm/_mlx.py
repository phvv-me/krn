"""KernelBench level 1, problem 40 in MLX: layer normalization of each sample over its flattened trailing axes."""

import mlx.core as mx
import numpy as np
from kbench import setup


def layernorm(x: mx.array) -> mx.array:
    out = mx.fast.layer_norm(x.reshape(x.shape[0], -1), None, None, 1e-5).reshape(x.shape)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(layernorm)(mx.array(x))))
