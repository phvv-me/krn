"""Exact GELU in Numba on the CPU: one parallel iteration per row, x times one half times one plus erf of x over root
two, in float32 with the float32 erf of the math library."""

import math

import numpy as np
from kbench import setup
from numba import njit, prange

HALF = np.float32(0.5)
ONE = np.float32(1.0)
ROOT2 = np.float32(math.sqrt(2.0))


@njit(parallel=True, fastmath=False)
def gelu_kernel(x, y):
    for r in prange(x.shape[0]):
        for c in range(x.shape[1]):
            v = x[r, c]
            y[r, c] = HALF * v * (ONE + math.erf(v / ROOT2))


def gelu(x):
    y = np.empty_like(x)
    gelu_kernel(x, y)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(gelu)(x))
