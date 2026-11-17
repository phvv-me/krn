"""KernelBench level 1, problem 43 in NumPy: 3D max pooling, kernel 3, stride 2, padding 1, dilation 3, in float32."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING, DILATION = 3, 2, 1, 3


def max_pool3d(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0)) + ((PADDING, PADDING),) * 3, constant_values=-np.inf)
    span = DILATION * (KERNEL - 1) + 1
    windows = sliding_window_view(padded, (span,) * 3, axis=(2, 3, 4))
    windows = windows[:, :, ::STRIDE, ::STRIDE, ::STRIDE, ::DILATION, ::DILATION, ::DILATION]
    return windows.max(axis=(5, 6, 7))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(max_pool3d)(x))
