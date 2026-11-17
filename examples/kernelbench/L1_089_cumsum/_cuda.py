"""Cumulative sum along each row in numba-cuda: one block of 1024 threads per row. The row is scanned in 1024-element
chunks with a Hillis-Steele inclusive scan in shared memory, and each chunk total is carried into the next chunk."""

import numpy as np
import pytest

try:
    from numba_cuda_mlir import cuda
except ImportError:
    from numba import cuda

from kbench import setup

THREADS = 1024


@cuda.jit
def cumsum_kernel(x, y):
    buf = cuda.shared.array(THREADS, np.float32)
    row = cuda.blockIdx.x
    t = cuda.threadIdx.x
    carry = np.float32(0.0)
    for lo in range(0, x.shape[1], THREADS):
        i = lo + t
        v = x[row, i] if i < x.shape[1] else np.float32(0.0)
        buf[t] = v
        cuda.syncthreads()
        step = 1
        while step < THREADS:
            left = buf[t - step] if t >= step else np.float32(0.0)
            cuda.syncthreads()
            v += left
            buf[t] = v
            cuda.syncthreads()
            step *= 2
        if i < x.shape[1]:
            y[row, i] = v + carry
        carry += buf[THREADS - 1]
        cuda.syncthreads()


def cumsum(x):
    y = cuda.device_array_like(x)
    cumsum_kernel[x.shape[0], THREADS](x, y)
    cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(cumsum)(cuda.to_device(x)).copy_to_host())
