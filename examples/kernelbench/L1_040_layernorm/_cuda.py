"""LayerNorm over the three trailing axes in numba-cuda, one sample per grid row. Each sample's sum is split over 256
blocks of 256 threads: the block partials are reduced in shared memory, then the centered squares the same way, and
the normalize pass rereads the 256 partials, so no kernel waits on the host. Two-pass statistics in float32."""

import math

import numpy as np
import pytest

try:
    from numba_cuda_mlir import cuda
except ImportError:
    from numba import cuda

from kbench import setup

THREADS = 256
ONE = np.float32(1.0)
EPS = np.float32(1e-5)


@cuda.jit(device=True)
def block_total(buf, v):
    t = cuda.threadIdx.x
    cuda.syncthreads()
    buf[t] = v
    cuda.syncthreads()
    step = THREADS // 2
    while step > 0:
        if t < step:
            buf[t] += buf[t + step]
        cuda.syncthreads()
        step //= 2
    return buf[0]


@cuda.jit(device=True)
def sample_mean(buf, parts, b, n):
    return block_total(buf, parts[b, cuda.threadIdx.x]) / np.float32(n)


@cuda.jit
def sum_partials(x, parts):
    buf = cuda.shared.array(THREADS, np.float32)
    b = cuda.blockIdx.y
    t = cuda.threadIdx.x
    acc = np.float32(0.0)
    for i in range(cuda.blockIdx.x * THREADS + t, x.shape[1], THREADS * cuda.gridDim.x):
        acc += x[b, i]
    total = block_total(buf, acc)
    if t == 0:
        parts[b, cuda.blockIdx.x] = total


@cuda.jit
def square_partials(x, parts, squares):
    buf = cuda.shared.array(THREADS, np.float32)
    b = cuda.blockIdx.y
    t = cuda.threadIdx.x
    mean = sample_mean(buf, parts, b, x.shape[1])
    acc = np.float32(0.0)
    for i in range(cuda.blockIdx.x * THREADS + t, x.shape[1], THREADS * cuda.gridDim.x):
        d = x[b, i] - mean
        acc += d * d
    total = block_total(buf, acc)
    if t == 0:
        squares[b, cuda.blockIdx.x] = total


@cuda.jit
def normalize_kernel(x, parts, squares, y):
    buf = cuda.shared.array(THREADS, np.float32)
    b = cuda.blockIdx.y
    t = cuda.threadIdx.x
    mean = sample_mean(buf, parts, b, x.shape[1])
    variance = block_total(buf, squares[b, t]) / np.float32(x.shape[1])
    scale = ONE / math.sqrt(variance + EPS)
    for i in range(cuda.blockIdx.x * THREADS + t, x.shape[1], THREADS * cuda.gridDim.x):
        y[b, i] = (x[b, i] - mean) * scale


def layernorm(x):
    rows = x.reshape(x.shape[0], x.size // x.shape[0])
    y = cuda.device_array_like(x)
    parts = cuda.device_array((x.shape[0], THREADS), np.float32)
    squares = cuda.device_array((x.shape[0], THREADS), np.float32)
    grid = (THREADS, x.shape[0])
    sum_partials[grid, THREADS](rows, parts)
    square_partials[grid, THREADS](rows, parts, squares)
    normalize_kernel[grid, THREADS](rows, parts, squares, y.reshape(rows.shape))
    cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(layernorm)(cuda.to_device(x)).copy_to_host())
