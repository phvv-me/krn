"""KernelBench level 1, problem 41 in NumPy: 1D max pooling, kernel 8, stride 1, padding 4, dilation 3, in float32."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING, DILATION = 8, 1, 4, 3


def max_pool1d(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0), (PADDING, PADDING)), constant_values=-np.inf)
    span = DILATION * (KERNEL - 1) + 1
    return sliding_window_view(padded, span, axis=2)[:, :, ::STRIDE, ::DILATION].max(axis=3)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(max_pool1d)(x))
