"""KernelBench level 1, problem 62 in NumPy: the valid 2D cross-correlation with an asymmetric kernel, in float32."""

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view


def conv2d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.einsum("ncxyij,ocij->noxy", sliding_window_view(x, w.shape[2:], axis=(2, 3)), w)


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv2d)(x, w))
