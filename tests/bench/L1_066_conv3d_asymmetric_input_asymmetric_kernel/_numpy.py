"""KernelBench level 1, problem 66 in NumPy: the 3D convolution over sliding windows, one einsum per group."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view

STRIDE, PADDING, DILATION, GROUPS = (1, 1, 1), (0, 0, 0), (1, 1, 1), 1


def conv3d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0), *((p, p) for p in PADDING)))
    spans = tuple(DILATION[i] * (w.shape[2 + i] - 1) + 1 for i in range(3))
    windows = sliding_window_view(padded, spans, axis=(2, 3, 4))[
        :, :, :: STRIDE[0], :: STRIDE[1], :: STRIDE[2], :: DILATION[0], :: DILATION[1], :: DILATION[2]
    ]
    in_per_group, out_per_group = w.shape[1], w.shape[0] // GROUPS
    out = np.empty((x.shape[0], w.shape[0], *windows.shape[2:5]), np.float32)
    for g in range(GROUPS):
        outs = slice(g * out_per_group, (g + 1) * out_per_group)
        channels = slice(g * in_per_group, (g + 1) * in_per_group)
        out[:, outs] = np.einsum("nixyzabc,oiabc->noxyz", windows[:, channels], w[outs])
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv3d)(x, w))
