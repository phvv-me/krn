"""Row softmax in numba-cuda: one block of 256 threads per row. Each thread streams its columns with an online maximum
and scaled sum, a shared-memory tree merges the (maximum, sum) pairs, and the write pass normalizes, so one kernel
serves any row length. The online softmax of the study's 520 version, with the row split across the block. The output
is kept between calls of one shape, as a pooled allocator would, and nothing in the call synchronizes: the harness's
context synchronize waits for the launch."""

import math
from functools import lru_cache

import numpy as np
import pytest

try:
    from numba_cuda_mlir import cuda
except ImportError:
    from numba import cuda

from kbench import setup

THREADS = 256


@cuda.jit
def softmax_kernel(x, y):
    row = cuda.blockIdx.x
    t = cuda.threadIdx.x
    peaks = cuda.shared.array(THREADS, np.float32)
    sums = cuda.shared.array(THREADS, np.float32)
    peak = np.float32(-3.0e38)
    total = np.float32(0.0)
    for c in range(t, x.shape[1], THREADS):
        v = x[row, c]
        new_peak = max(peak, v)
        total = total * math.exp(peak - new_peak) + math.exp(v - new_peak)
        peak = new_peak
    peaks[t] = peak
    sums[t] = total
    cuda.syncthreads()
    step = THREADS // 2
    while step > 0:
        if t < step:
            other = peaks[t + step]
            new_peak = max(peaks[t], other)
            sums[t] = sums[t] * math.exp(peaks[t] - new_peak) + sums[t + step] * math.exp(other - new_peak)
            peaks[t] = new_peak
        cuda.syncthreads()
        step //= 2
    for c in range(t, x.shape[1], THREADS):
        y[row, c] = math.exp(x[row, c] - peaks[0]) / sums[0]


@lru_cache(maxsize=1)
def _output(shape: tuple[int, ...], dtype: np.dtype):
    return cuda.device_array(shape, dtype)


def softmax_rows(x):
    y = _output(x.shape, x.dtype)
    softmax_kernel[x.shape[0], THREADS](x, y)
    return y


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(cuda.to_device(x)).copy_to_host())
