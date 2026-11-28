"""Sum over the middle axis, kept as an axis of length one, in Numba on the CPU: one parallel iteration per sample. The
loops run over the reduced axis outside the columns, so each row streams through the cache and every column
accumulates its terms in float32, in order, into the output."""

import numpy as np
from kbench import setup
from numba import njit, prange


@njit(parallel=True, fastmath=False)
def sum_dim1_kernel(x, y):
    for b in prange(x.shape[0]):
        for i in range(x.shape[1]):
            for j in range(x.shape[2]):
                y[b, 0, j] += x[b, i, j]


def sum_dim1(x):
    y = np.zeros((x.shape[0], 1, x.shape[2]), np.float32)
    sum_dim1_kernel(x, y)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(sum_dim1)(x))
