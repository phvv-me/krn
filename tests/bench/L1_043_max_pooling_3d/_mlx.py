"""KernelBench level 1, problem 43 in MLX: 3D max pooling, kernel 3, stride 2, padding 1, dilation 3. `mlx.nn` pooling
takes no dilation, so the input is padded with -inf and the 27 strided slices meet in one compiled maximum."""

import mlx.core as mx
import numpy as np
from kbench import setup

KERNEL, STRIDE, PADDING, DILATION = 3, 2, 1, 3


@mx.compile
def _pooled(x: mx.array) -> mx.array:
    pad = ((0, 0), (0, 0), (PADDING, PADDING), (PADDING, PADDING), (PADDING, PADDING))
    padded = mx.pad(x, pad, constant_values=float("-inf"))
    spans = [STRIDE * ((size + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE) for size in x.shape[2:]]
    out = None
    for i in range(KERNEL):
        for j in range(KERNEL):
            for k in range(KERNEL):
                a, b, c = i * DILATION, j * DILATION, k * DILATION
                window = padded[
                    :, :, a : a + spans[0] + 1 : STRIDE, b : b + spans[1] + 1 : STRIDE, c : c + spans[2] + 1 : STRIDE
                ]
                out = window if out is None else mx.maximum(out, window)
    return out


def max_pool3d(x: mx.array) -> mx.array:
    out = _pooled(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(max_pool3d)(mx.array(x))))
