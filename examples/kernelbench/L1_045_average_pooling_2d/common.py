"""KernelBench level 1, problem 45: 2D average pooling, kernel 11, stride 11, no padding, computed in float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE = 11, 11


def reference(x: np.ndarray) -> np.ndarray:
    """The mean of each square window in float64, over the whole kernel: the windows tile the input with no padding."""
    windows = sliding_window_view(x.astype(np.float64), (KERNEL, KERNEL), axis=(2, 3))[:, :, ::STRIDE, ::STRIDE]
    return windows.mean(axis=(4, 5))
