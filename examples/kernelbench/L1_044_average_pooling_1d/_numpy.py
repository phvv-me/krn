"""KernelBench level 1, problem 44 in NumPy: 1D average pooling, kernel 8, stride 1, padding 4, in float32."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING = 8, 1, 4


def avg_pool1d(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0), (PADDING, PADDING)))
    return sliding_window_view(padded, KERNEL, axis=2)[:, :, ::STRIDE].mean(axis=3)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(avg_pool1d)(x))
