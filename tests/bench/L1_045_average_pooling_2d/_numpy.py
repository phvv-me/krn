"""KernelBench level 1, problem 45 in NumPy: 2D average pooling, kernel 11, stride 11, no padding, in float32."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE = 11, 11


def avg_pool2d(x: np.ndarray) -> np.ndarray:
    windows = sliding_window_view(x, (KERNEL, KERNEL), axis=(2, 3))[:, :, ::STRIDE, ::STRIDE]
    return windows.mean(axis=(4, 5))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(avg_pool2d)(x))
