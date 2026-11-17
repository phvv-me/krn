"""KernelBench level 1, problem 43: 3D max pooling, kernel 3, stride 2, padding 1, dilation 3, computed in float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

KERNEL, STRIDE, PADDING, DILATION = 3, 2, 1, 3


def reference(x: np.ndarray) -> np.ndarray:
    """The maximum of each dilated window in float64, padded with -inf so that padding never wins: exact for every
    float32 input."""
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0)) + ((PADDING, PADDING),) * 3, constant_values=-np.inf)
    span = DILATION * (KERNEL - 1) + 1
    windows = sliding_window_view(padded, (span,) * 3, axis=(2, 3, 4))
    windows = windows[:, :, ::STRIDE, ::STRIDE, ::STRIDE, ::DILATION, ::DILATION, ::DILATION]
    return windows.max(axis=(5, 6, 7))
