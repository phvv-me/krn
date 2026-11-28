"""C = A.T @ B in Numba on the CPU with A stored as (K, M): one parallel iteration per row of C. The loops run row,
inner, column, and every element sums its K products in float32 in ascending k, the order of the dot product."""

import numpy as np
from kbench import setup
from numba import njit, prange


@njit(parallel=True, fastmath=False)
def matmul_at_kernel(a_t, b, c):
    for i in prange(a_t.shape[1]):
        for k in range(a_t.shape[0]):
            aki = a_t[k, i]
            for j in range(b.shape[1]):
                c[i, j] += aki * b[k, j]


def matmul_at(a_t, b):
    c = np.zeros((a_t.shape[1], b.shape[1]), np.float32)
    matmul_at_kernel(a_t, b, c)
    return c


@setup
def check(data, bench):
    a_t, b = data.inputs
    data.check(bench(matmul_at)(a_t, b))
