"""Cumulative sum along each row in numba-cuda: one block of 256 threads per row, the row walked in 1024-value chunks.
Each thread scans its four consecutive values in registers, a warp scans the thread totals with shfl_up_sync, and one
barrier per chunk publishes the eight warp totals, which every thread adds below its warp along with the row's carry.
The warp totals alternate between two shared slots, so the next chunk never overwrites a total still being read. The
warp-scan block scan of CUB's BlockScanWarpScans (cub/block/specializations/block_scan_warp_scans.cuh), with the chunk
carry of a decoupled row loop. The output is kept between calls of one shape, as a pooled allocator would, and nothing
in the call synchronizes: the harness's context synchronize waits for the launch."""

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
PER_THREAD = 4
CHUNK = THREADS * PER_THREAD
FULL = 0xFFFFFFFF
ZERO = np.float32(0.0)


@cuda.jit
def cumsum_kernel(x, y):
    totals = cuda.shared.array((2, WARPS), np.float32)
    row = cuda.blockIdx.x
    t = cuda.threadIdx.x
    lane, warp = t % 32, t // 32
    n = x.shape[1]
    carry = ZERO
    slot = 0
    for lo in range(0, n, CHUNK):
        i = lo + t * PER_THREAD
        p0 = x[row, i] if i < n else ZERO
        p1 = p0 + (x[row, i + 1] if i + 1 < n else ZERO)
        p2 = p1 + (x[row, i + 2] if i + 2 < n else ZERO)
        p3 = p2 + (x[row, i + 3] if i + 3 < n else ZERO)
        inclusive = p3
        offset = 1
        while offset < 32:
            up = cuda.shfl_up_sync(FULL, inclusive, offset)
            if lane >= offset:
                inclusive += up
            offset *= 2
        below = cuda.shfl_up_sync(FULL, inclusive, 1)
        if lane == 31:
            totals[slot, warp] = inclusive
        cuda.syncthreads()
        prefix = carry
        for w in range(WARPS):
            total = totals[slot, w]
            if w < warp:
                prefix += total
            carry += total
        if lane > 0:
            prefix += below
        if i < n:
            y[row, i] = prefix + p0
        if i + 1 < n:
            y[row, i + 1] = prefix + p1
        if i + 2 < n:
            y[row, i + 2] = prefix + p2
        if i + 3 < n:
            y[row, i + 3] = prefix + p3
        slot ^= 1


@lru_cache(maxsize=1)
def _output(shape: tuple[int, ...], dtype: np.dtype):
    return cuda.device_array(shape, dtype)


def cumsum(x):
    y = _output(x.shape, x.dtype)
    cumsum_kernel[x.shape[0], THREADS](x, y)
    return y


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(cumsum)(cuda.to_device(x)).copy_to_host())
