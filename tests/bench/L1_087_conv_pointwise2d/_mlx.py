"""KernelBench level 1, problem 87 in MLX: a pointwise (1 by 1) 2D convolution, `mx.conv2d` in MLX's channels-last
layout. The input and weight are laid out channels-last once outside the timed call, and the output is read back
channels-first for the check."""

import mlx.core as mx
import numpy as np
from kbench import setup
from kbench.mlx import hold, to_numpy

STRIDE, PADDING, DILATION = 1, 0, 1


def conv2d(x: mx.array, w: mx.array) -> mx.array:
    out = mx.conv2d(x, w, stride=STRIDE, padding=PADDING, dilation=DILATION)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = (hold(np.moveaxis(v, 1, -1)) for v in data.inputs)
    data.check(np.moveaxis(to_numpy(bench(conv2d)(x, w)), -1, 1))
