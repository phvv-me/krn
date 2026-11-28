"""KernelBench level 1, the poolings: the maximum or the mean of each window over any number of spatial axes, in
float64. Padding is -inf for a maximum, so it never wins, and zero for a mean, which divides by the whole window."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def reference(x: np.ndarray, kind: str, kernel: int, stride: int, padding: int = 0, dilation: int = 1) -> np.ndarray:
    rank = x.ndim - 2
    pads = ((0, 0), (0, 0), *((padding, padding),) * rank)
    padded = np.pad(x.astype(np.float64), pads, constant_values=-np.inf if kind == "max" else 0.0)
    windows = sliding_window_view(padded, (dilation * (kernel - 1) + 1,) * rank, axis=tuple(range(2, x.ndim)))
    windows = windows[(..., *(slice(None, None, stride),) * rank, *(slice(None, None, dilation),) * rank)]
    taps = tuple(range(x.ndim, x.ndim + rank))
    return windows.max(axis=taps) if kind == "max" else windows.mean(axis=taps)
