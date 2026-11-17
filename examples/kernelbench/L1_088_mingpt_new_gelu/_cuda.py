"""MinGPT's tanh GELU in numba-cuda: one thread per element on a grid of columns by rows, 0.5 x (1 + tanh(sqrt(2 / pi)
(x + 0.044715 x^3))) in float32 with the device tanhf. The guarded element write of numba-cuda's vecadd doc test."""

import math

import numpy as np
import pytest

try:
    from numba_cuda_mlir import cuda
except ImportError:
    from numba import cuda

from kbench import setup

HALF = np.float32(0.5)
ONE = np.float32(1.0)
SQRT_2_OVER_PI = np.float32(math.sqrt(2.0 / math.pi))
CUBIC = np.float32(0.044715)
THREADS = 256


@cuda.jit
def new_gelu_kernel(x, y):
    c, r = cuda.grid(2)
    if r < x.shape[0] and c < x.shape[1]:
        v = x[r, c]
        y[r, c] = HALF * v * (ONE + math.tanh(SQRT_2_OVER_PI * (v + CUBIC * v * v * v)))


def new_gelu(x):
    y = cuda.device_array_like(x)
    new_gelu_kernel[((x.shape[1] + THREADS - 1) // THREADS, x.shape[0]), (THREADS, 1)](x, y)
    cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(new_gelu)(cuda.to_device(x)).copy_to_host())
