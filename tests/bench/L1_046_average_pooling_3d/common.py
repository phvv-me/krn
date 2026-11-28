"""KernelBench level 1, problem 46: 3D average pooling, kernel 3, stride 2, padding 1, computed in float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING = 3, 2, 1


def reference(x: np.ndarray) -> np.ndarray:
    """The mean of each cubic window in float64 over the whole kernel, the padding counted as zeros as torch
    counts it."""
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0)) + ((PADDING, PADDING),) * 3)
    windows = sliding_window_view(padded, (KERNEL,) * 3, axis=(2, 3, 4))[:, :, ::STRIDE, ::STRIDE, ::STRIDE]
    return windows.mean(axis=(5, 6, 7))
