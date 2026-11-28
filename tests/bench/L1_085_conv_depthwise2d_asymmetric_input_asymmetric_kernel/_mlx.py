"""KernelBench level 1, problem 85 in MLX: a depthwise 2D convolution of an asymmetric input with an asymmetric kernel,
`mx.conv2d` with one group a channel, in MLX's channels-last layout. The input and weight are laid out channels-last
once outside the timed call, and the output is read back channels-first for the check."""

import mlx.core as mx
import numpy as np
from kbench import setup


def depthwise(x: mx.array, w: mx.array) -> mx.array:
    out = mx.conv2d(x, w, groups=x.shape[-1])
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = (mx.array(np.moveaxis(v, 1, -1)) for v in data.inputs)
    data.check(np.moveaxis(np.array(bench(depthwise)(x, w)), -1, 1))
