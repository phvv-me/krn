"""KernelBench level 1, problem 46 in NumPy: 3D average pooling, kernel 3, stride 2, padding 1, in float32."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING = 3, 2, 1


def avg_pool3d(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0)) + ((PADDING, PADDING),) * 3)
    windows = sliding_window_view(padded, (KERNEL,) * 3, axis=(2, 3, 4))[:, :, ::STRIDE, ::STRIDE, ::STRIDE]
    return windows.mean(axis=(5, 6, 7))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(avg_pool3d)(x))
