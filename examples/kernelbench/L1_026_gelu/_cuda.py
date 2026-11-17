"""Exact GELU in numba-cuda: one thread per element on a grid of columns by rows, x times one half times one plus erf of
x over root two, in float32 with the device erff. The guarded element write of numba-cuda's vecadd doc test, on the 2D
grid of its matmul example."""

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
ROOT2 = np.float32(math.sqrt(2.0))
THREADS = 256


@cuda.jit
def gelu_kernel(x, y):
    c, r = cuda.grid(2)
    if r < x.shape[0] and c < x.shape[1]:
        v = x[r, c]
        y[r, c] = HALF * v * (ONE + math.erf(v / ROOT2))


def gelu(x):
    y = cuda.device_array_like(x)
    gelu_kernel[((x.shape[1] + THREADS - 1) // THREADS, x.shape[0]), (THREADS, 1)](x, y)
    cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(gelu)(cuda.to_device(x)).copy_to_host())
