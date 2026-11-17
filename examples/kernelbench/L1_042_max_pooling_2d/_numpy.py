"""KernelBench level 1, problem 42 in NumPy: 2D max pooling, kernel 4, stride 1, padding 1, dilation 1, in float32."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING, DILATION = 4, 1, 1, 1


def max_pool2d(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0), (PADDING, PADDING), (PADDING, PADDING)), constant_values=-np.inf)
    span = DILATION * (KERNEL - 1) + 1
    windows = sliding_window_view(padded, (span, span), axis=(2, 3))[:, :, ::STRIDE, ::STRIDE, ::DILATION, ::DILATION]
    return windows.max(axis=(4, 5))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(max_pool2d)(x))
