"""KernelBench level 1, problem 80 in MLX: a 2D convolution, padding (2, 4) and dilation (2, 3), `mx.conv2d` in MLX's
channels-last layout. The input and weight are laid out channels-last once outside the timed call, and the output is
read back channels-first for the check."""

import mlx.core as mx
import numpy as np
from kbench import setup

STRIDE, PADDING, DILATION = (1, 1), (2, 4), (2, 3)


def conv2d(x: mx.array, w: mx.array) -> mx.array:
    out = mx.conv2d(x, w, stride=STRIDE, padding=PADDING, dilation=DILATION)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = (mx.array(np.moveaxis(v, 1, -1)) for v in data.inputs)
    data.check(np.moveaxis(np.array(bench(conv2d)(x, w)), -1, 1))
