"""KernelBench level 1, problem 86: a depthwise 2D convolution with stride 1 and padding 1, then a pointwise 1 by 1
convolution, in float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PADDING = 1


def reference(x: np.ndarray, depthwise: np.ndarray, pointwise: np.ndarray) -> np.ndarray:
    """The depthwise stage on the zero-padded input: each channel's windows times that channel's taps, summed over the
    taps. The pointwise stage then mixes the channels at every pixel, in float64."""
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (PADDING, PADDING), (PADDING, PADDING)))
    windows = sliding_window_view(padded, depthwise.shape[2:], axis=(2, 3))
    mid = np.einsum("ncxyij,cij->ncxy", windows, depthwise[:, 0].astype(np.float64))
    return np.einsum("ncxy,oc->noxy", mid, pointwise[:, :, 0, 0].astype(np.float64))
