"""Square matrix product C = A @ B in Numba on the CPU: one parallel iteration per row of C. The loops run row, inner,
column, so each row of B streams through the cache, and every element sums its K products in float32 in ascending k,
the order of the dot product."""

import numpy as np
from kbench import setup
from numba import njit, prange


@njit(parallel=True, fastmath=False)
def matmul_kernel(a, b, c):
    for i in prange(a.shape[0]):
        for k in range(a.shape[1]):
            aik = a[i, k]
            for j in range(b.shape[1]):
                c[i, j] += aik * b[k, j]


def matmul(a, b):
    c = np.zeros((a.shape[0], b.shape[1]), np.float32)
    matmul_kernel(a, b, c)
    return c


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(matmul)(a, b))
