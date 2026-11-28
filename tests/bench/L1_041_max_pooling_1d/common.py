"""KernelBench level 1, problem 41: 1D max pooling, kernel 8, stride 1, padding 4, dilation 3, computed in float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING, DILATION = 8, 1, 4, 3


def reference(x: np.ndarray) -> np.ndarray:
    """The maximum of each dilated window in float64, padded with -inf so that padding never wins: exact for every
    float32 input."""
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (PADDING, PADDING)), constant_values=-np.inf)
    span = DILATION * (KERNEL - 1) + 1
    return sliding_window_view(padded, span, axis=2)[:, :, ::STRIDE, ::DILATION].max(axis=3)
