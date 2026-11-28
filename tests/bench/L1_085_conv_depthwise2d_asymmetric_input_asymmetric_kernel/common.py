"""KernelBench level 1, problem 85: a depthwise 2D convolution with stride 1, no padding and one filter per channel, in
float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each channel's valid windows multiplied by that channel's filter taps and summed over the taps, in float64."""
    windows = sliding_window_view(x.astype(np.float64), w.shape[2:], axis=(2, 3))
    return np.einsum("ncxyij,cij->ncxy", windows, w[:, 0].astype(np.float64))
