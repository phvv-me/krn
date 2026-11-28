"""KernelBench level 1, problem 86 in NumPy: the depthwise stage then the pointwise stage, in float32."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view

PADDING = 1


def depthwise_separable(x: np.ndarray, depthwise: np.ndarray, pointwise: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0), (PADDING, PADDING), (PADDING, PADDING)))
    windows = sliding_window_view(padded, depthwise.shape[2:], axis=(2, 3))
    mid = np.einsum("ncxyij,cij->ncxy", windows, depthwise[:, 0])
    return np.einsum("ncxy,oc->noxy", mid, pointwise[:, :, 0, 0])


@setup
def check(data, bench):
    x, depthwise, pointwise = data.inputs
    data.check(bench(depthwise_separable)(x, depthwise, pointwise))
