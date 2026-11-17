"""Row softmax in Numba on the CPU: one parallel iteration per row, its columns walked in order with an online maximum
and scaled sum, then the write pass normalizes. Float32 throughout, with the float32 exponential of the math library."""

import math

import numpy as np
from kbench import setup
from numba import njit, prange


@njit(parallel=True, fastmath=False)
def softmax_kernel(x, y):
    for r in prange(x.shape[0]):
        peak = np.float32(-3.0e38)
        total = np.float32(0.0)
        for c in range(x.shape[1]):
            new_peak = max(peak, x[r, c])
            total = total * math.exp(peak - new_peak) + math.exp(x[r, c] - new_peak)
            peak = new_peak
        for c in range(x.shape[1]):
            y[r, c] = math.exp(x[r, c] - peak) / total


def softmax_rows(x):
    y = np.empty_like(x)
    softmax_kernel(x, y)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(softmax_rows)(x))
