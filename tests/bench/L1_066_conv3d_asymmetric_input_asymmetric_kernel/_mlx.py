"""KernelBench level 1, problem 66 in MLX: a 3D convolution of an asymmetric input with an asymmetric kernel,
`mx.conv3d` in MLX's channels-last layout. The input and weight are laid out channels-last once outside the timed
call, and the output is read back channels-first for the check."""

import mlx.core as mx
import numpy as np
from kbench import setup

STRIDE, PADDING, DILATION = 1, 0, 1


def conv3d(x: mx.array, w: mx.array) -> mx.array:
    out = mx.conv3d(x, w, stride=STRIDE, padding=PADDING, dilation=DILATION)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = (mx.array(np.moveaxis(v, 1, -1)) for v in data.inputs)
    data.check(np.moveaxis(np.array(bench(conv3d)(x, w)), -1, 1))
