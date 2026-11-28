"""Cumulative sum along each row in Numba on the CPU: one parallel iteration per row, the running total kept in float32
and each prefix written as it is reached."""

import numpy as np
from kbench import setup
from numba import njit, prange


@njit(parallel=True, fastmath=False)
def cumsum_kernel(x, y):
    for r in prange(x.shape[0]):
        total = np.float32(0.0)
        for c in range(x.shape[1]):
            total += x[r, c]
            y[r, c] = total


def cumsum(x):
    y = np.empty_like(x)
    cumsum_kernel(x, y)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cumsum)(x))
