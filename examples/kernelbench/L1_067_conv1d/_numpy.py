"""KernelBench level 1, problem 67 in NumPy: the 1D convolution over sliding windows, one einsum per group."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view

STRIDE, PADDING, DILATION, GROUPS = 1, 0, 1, 1


def conv1d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0), (PADDING, PADDING)))
    span = DILATION * (w.shape[2] - 1) + 1
    windows = sliding_window_view(padded, span, axis=2)[:, :, ::STRIDE, ::DILATION]
    in_per_group, out_per_group = w.shape[1], w.shape[0] // GROUPS
    out = np.empty((x.shape[0], w.shape[0], windows.shape[2]), np.float32)
    for g in range(GROUPS):
        outs = slice(g * out_per_group, (g + 1) * out_per_group)
        channels = slice(g * in_per_group, (g + 1) * in_per_group)
        out[:, outs] = np.einsum("nilk,oik->nol", windows[:, channels], w[outs])
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv1d)(x, w))
