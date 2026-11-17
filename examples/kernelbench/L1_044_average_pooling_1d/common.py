"""KernelBench level 1, problem 44: 1D average pooling, kernel 8, stride 1, padding 4, computed in float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING = 8, 1, 4


def reference(x: np.ndarray) -> np.ndarray:
    """The mean of each window in float64 over the whole kernel, the padding counted as zeros as torch counts it."""
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (PADDING, PADDING)))
    return sliding_window_view(padded, KERNEL, axis=2)[:, :, ::STRIDE].mean(axis=3)
