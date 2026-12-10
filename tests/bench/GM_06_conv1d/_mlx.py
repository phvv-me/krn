"""GPU MODE problem 6 in MLX: the valid 1D convolution (cross-correlation) of a signal with a filter, `mx.conv1d` on
one channel in MLX's channels-last layout."""

import mlx.core as mx
import numpy as np
from kbench import setup


def conv1d(x: mx.array, w: mx.array) -> mx.array:
    if x.shape[0] < w.shape[0]:
        return x[:0]
    out = mx.conv1d(x.reshape(1, -1, 1), w.reshape(1, -1, 1)).reshape(-1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(np.array(bench(conv1d)(mx.array(x), mx.array(w))))
