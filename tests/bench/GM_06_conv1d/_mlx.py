"""GPU MODE problem 6 in MLX: the valid 1D convolution (cross-correlation) of a signal with a filter, `mx.conv1d` on
one channel in MLX's channels-last layout."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def conv1d(x: mx.array, w: mx.array) -> mx.array:
    if x.shape[0] < w.shape[0]:
        return x[:0]
    out = mx.conv1d(x.reshape(1, -1, 1), w.reshape(1, -1, 1)).reshape(-1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(to_numpy(bench(conv1d)(hold(x), hold(w))))
