"""KernelBench level 1, problem 86 in MLX: a depthwise separable 2D convolution, a depthwise `mx.conv2d` with padding 1
and one group a channel, then a pointwise one, in MLX's channels-last layout. The input and weights are laid out
channels-last once outside the timed call, and the output is read back channels-first for the check."""

import mlx.core as mx
import numpy as np
from kbench import setup
from kbench.mlx import hold, to_numpy

PADDING = 1


def depthwise_separable(x: mx.array, depthwise: mx.array, pointwise: mx.array) -> mx.array:
    out = mx.conv2d(mx.conv2d(x, depthwise, padding=PADDING, groups=x.shape[-1]), pointwise)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, depthwise, pointwise = (hold(np.moveaxis(v, 1, -1)) for v in data.inputs)
    data.check(np.moveaxis(to_numpy(bench(depthwise_separable)(x, depthwise, pointwise)), -1, 1))
