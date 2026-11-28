"""LayerNorm over the three trailing axes in numba-cuda, each sample split over up to 256 blocks of 256 threads on one
grid axis (block b * parts + p), so any batch launches and a short sample takes one block instead of 256. Three
kernels: block partial sums, centered squares against the mean every block rebuilds from the partials, and the
normalize pass, so no kernel waits on the host; a sample one block covers runs the three passes in one kernel instead.
Two-pass statistics in float32.

Block totals are warp shuffles (numba-cuda's shfl_xor_sync) then one partial per warp in shared memory, the reduction
of NVIDIA's "Faster Parallel Reductions on Kepler". The partials and the output are kept between calls of one shape,
as a pooled allocator would, and nothing in the call synchronizes: the harness's context synchronize waits for it.
numba-cuda-mlir 0.6 hangs when a conditional load feeds the shuffles, so the partials are read branch-free."""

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
WARPS = THREADS // 32
PER_BLOCK = 4096  # the fewest values a block streams before a sample is split further
FULL = 0xFFFFFFFF
ONE = np.float32(1.0)
EPS = np.float32(1e-5)


@cuda.jit(device=True)
def block_total(buf, v):
    t = cuda.threadIdx.x
    offset = 16
    while offset > 0:
        v += cuda.shfl_xor_sync(FULL, v, offset)
        offset //= 2
    cuda.syncthreads()
    if t % 32 == 0:
        buf[t // 32] = v
    cuda.syncthreads()
    total = np.float32(0.0)
    for w in range(WARPS):
        total += buf[w]
    return total


@cuda.jit(device=True)
def partials_total(buf, parts, b):
    t = cuda.threadIdx.x
    return block_total(buf, parts[b, t % parts.shape[1]] * np.float32(t < parts.shape[1]))


@cuda.jit
def sum_partials(x, parts):
    buf = cuda.shared.array(WARPS, np.float32)
    b, p = cuda.blockIdx.x // parts.shape[1], cuda.blockIdx.x % parts.shape[1]
    acc = np.float32(0.0)
    for i in range(p * THREADS + cuda.threadIdx.x, x.shape[1], THREADS * parts.shape[1]):
        acc += x[b, i]
    total = block_total(buf, acc)
    if cuda.threadIdx.x == 0:
        parts[b, p] = total


@cuda.jit
def square_partials(x, parts, squares):
    buf = cuda.shared.array(WARPS, np.float32)
    b, p = cuda.blockIdx.x // parts.shape[1], cuda.blockIdx.x % parts.shape[1]
    mean = partials_total(buf, parts, b) / np.float32(x.shape[1])
    acc = np.float32(0.0)
    for i in range(p * THREADS + cuda.threadIdx.x, x.shape[1], THREADS * parts.shape[1]):
        d = x[b, i] - mean
        acc += d * d
    total = block_total(buf, acc)
    if cuda.threadIdx.x == 0:
        squares[b, p] = total


@cuda.jit
def normalize_kernel(x, parts, squares, y):
    buf = cuda.shared.array(WARPS, np.float32)
    b, p = cuda.blockIdx.x // parts.shape[1], cuda.blockIdx.x % parts.shape[1]
    mean = partials_total(buf, parts, b) / np.float32(x.shape[1])
    variance = partials_total(buf, squares, b) / np.float32(x.shape[1])
    scale = ONE / math.sqrt(variance + EPS)
    for i in range(p * THREADS + cuda.threadIdx.x, x.shape[1], THREADS * parts.shape[1]):
        y[b, i] = (x[b, i] - mean) * scale


@cuda.jit
def layernorm_rows(x, y):
    buf = cuda.shared.array(WARPS, np.float32)
    b = cuda.blockIdx.x
    acc = np.float32(0.0)
    for i in range(cuda.threadIdx.x, x.shape[1], THREADS):
        acc += x[b, i]
    mean = block_total(buf, acc) / np.float32(x.shape[1])
    acc = np.float32(0.0)
    for i in range(cuda.threadIdx.x, x.shape[1], THREADS):
        d = x[b, i] - mean
        acc += d * d
    scale = ONE / math.sqrt(block_total(buf, acc) / np.float32(x.shape[1]) + EPS)
    for i in range(cuda.threadIdx.x, x.shape[1], THREADS):
        y[b, i] = (x[b, i] - mean) * scale


@lru_cache(maxsize=1)
def _buffers(shape: tuple[int, ...], dtype: np.dtype, parts: int):
    return (
        cuda.device_array(shape, dtype),
        cuda.device_array((shape[0], parts), np.float32),
        cuda.device_array((shape[0], parts), np.float32),
    )


def layernorm(x):
    batch, n = x.shape[0], x.size // x.shape[0]
    parts = min(THREADS, (n + PER_BLOCK - 1) // PER_BLOCK)
    y, sums, squares = _buffers(x.shape, x.dtype, parts)
    rows, out = x.reshape(batch, n), y.reshape(batch, n)
    if parts == 1:
        layernorm_rows[batch, THREADS](rows, out)
        return y
    grid = batch * parts
    sum_partials[grid, THREADS](rows, sums)
    square_partials[grid, THREADS](rows, sums, squares)
    normalize_kernel[grid, THREADS](rows, sums, squares, out)
    return y


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(layernorm)(cuda.to_device(x)).copy_to_host())
