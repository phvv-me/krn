"""MinGPT's tanh GELU in Numba on the CPU: one parallel iteration per row, 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715
x^3))) in float32 with the float32 tanh of the math library."""

import math

import numpy as np
from kbench import setup
from numba import njit, prange

HALF = np.float32(0.5)
ONE = np.float32(1.0)
SQRT_2_OVER_PI = np.float32(math.sqrt(2.0 / math.pi))
CUBIC = np.float32(0.044715)


@njit(parallel=True, fastmath=False)
def new_gelu_kernel(x, y):
    for r in prange(x.shape[0]):
        for c in range(x.shape[1]):
            v = x[r, c]
            y[r, c] = HALF * v * (ONE + math.tanh(SQRT_2_OVER_PI * (v + CUBIC * v * v * v)))


def new_gelu(x):
    y = np.empty_like(x)
    new_gelu_kernel(x, y)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(new_gelu)(x))
