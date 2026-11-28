"""KernelBench level 1, problem 42 in MLX: 2D max pooling, kernel 4, stride 1, padding 1, the input padded with -inf
and the kernel's slices meeting in one compiled maximum, in the channels-first layout the input has."""

import mlx.core as mx
import numpy as np
from kbench import setup

KERNEL, STRIDE, PADDING = 4, 1, 1


@mx.compile
def _pooled(x: mx.array) -> mx.array:
    padded = mx.pad(x, ((0, 0), (0, 0), (PADDING, PADDING), (PADDING, PADDING)), constant_values=float("-inf"))
    rows = STRIDE * ((x.shape[2] + 2 * PADDING - KERNEL) // STRIDE)
    cols = STRIDE * ((x.shape[3] + 2 * PADDING - KERNEL) // STRIDE)
    out = None
    for i in range(KERNEL):
        for j in range(KERNEL):
            window = padded[:, :, i : i + rows + 1 : STRIDE, j : j + cols + 1 : STRIDE]
            out = window if out is None else mx.maximum(out, window)
    return out


def max_pool2d(x: mx.array) -> mx.array:
    out = _pooled(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(max_pool2d)(mx.array(x))))
