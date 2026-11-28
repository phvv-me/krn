"""KernelBench level 1, problem 83 in NumPy: the depthwise 2D cross-correlation, each channel with its own filter, in
float32."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view


def depthwise_conv2d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.einsum("ncxyij,cij->ncxy", sliding_window_view(x, w.shape[2:], axis=(2, 3)), w[:, 0])


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(depthwise_conv2d)(x, w))
