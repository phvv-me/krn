"""KernelBench level 1, problem 62: a 2D convolution, asymmetric kernel, stride 1, no padding, in float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Cross-correlation of each image with each filter over its channels, accumulated in float64."""
    windows = sliding_window_view(x.astype(np.float64), w.shape[2:], axis=(2, 3))
    return np.einsum("ncxyij,ocij->noxy", windows, w.astype(np.float64))
