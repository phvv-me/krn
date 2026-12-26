"""KernelBench level 1, problems 86 and 87 in MLX: a depthwise `mx.conv2d` with padding 1 and one group a channel and
then a pointwise one, or the pointwise one alone, in MLX's channels-last layout. The input and weights are laid out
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


def pointwise_conv2d(x: mx.array, w: mx.array) -> mx.array:
    out = mx.conv2d(x, w)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    held = [hold(np.moveaxis(v, 1, -1)) for v in data.inputs]
    convolve = pointwise_conv2d if len(held) == 2 else depthwise_separable
    data.check(np.moveaxis(to_numpy(bench(convolve)(*held)), -1, 1))
