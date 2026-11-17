"""KernelBench level 1, problem 42: 2D max pooling, kernel 4, stride 1, padding 1, dilation 1, computed in float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING, DILATION = 4, 1, 1, 1


def reference(x: np.ndarray) -> np.ndarray:
    """The maximum of each dilated window in float64, padded with -inf so that padding never wins: exact for every
    float32 input."""
    padded = np.pad(
        x.astype(np.float64), ((0, 0), (0, 0), (PADDING, PADDING), (PADDING, PADDING)), constant_values=-np.inf
    )
    span = DILATION * (KERNEL - 1) + 1
    windows = sliding_window_view(padded, (span, span), axis=(2, 3))[:, :, ::STRIDE, ::STRIDE, ::DILATION, ::DILATION]
    return windows.max(axis=(4, 5))
