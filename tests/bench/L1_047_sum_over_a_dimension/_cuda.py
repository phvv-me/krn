"""Sum over the middle axis, kept as an axis of length one, in numba-cuda: one thread per output (sample, column). Each
thread folds its column of the reduced axis in order, so the threads of a warp read neighboring columns and the loads
coalesce. The per-thread dot product of numba-cuda's matmul doc test with the sum in place of the product."""

import numpy as np
import pytest

try:
    from numba_cuda_mlir import cuda
except ImportError:
    from numba import cuda

from kbench import setup

THREADS = 256


@cuda.jit
def sum_dim1_kernel(x, y):
    j, b = cuda.grid(2)
    if b < x.shape[0] and j < x.shape[2]:
        acc = np.float32(0.0)
        for i in range(x.shape[1]):
            acc += x[b, i, j]
        y[b, 0, j] = acc


def sum_dim1(x):
    y = cuda.device_array((x.shape[0], 1, x.shape[2]), np.float32)
    sum_dim1_kernel[((x.shape[2] + THREADS - 1) // THREADS, x.shape[0]), (THREADS, 1)](x, y)
    cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(sum_dim1)(cuda.to_device(x)).copy_to_host())
