"""C = A @ B and C = A.T @ B in Numba-CUDA-MLIR: one 32 by 32 block per tile of C, the operand tiles staged in shared
memory with a float32 accumulator and ragged edges loaded as zero. The fast_matmul example of numba-cuda's doc tests,
with the K loop in steps of the tile in place of the square grid. A stored as (K, M) is loaded along M, so the global
reads stay coalesced, and the block reads the staged tile through its transpose."""

from functools import partial

import numpy as np
import pytest
from kbench import setup
from numba_cuda_mlir import cuda

TILE = 32


@cuda.jit
def matmul_kernel(a, b, c):
    sa = cuda.shared.array((TILE, TILE), np.float32)
    sb = cuda.shared.array((TILE, TILE), np.float32)
    ty = cuda.threadIdx.y
    tx = cuda.threadIdx.x
    row = cuda.blockIdx.y * TILE + ty
    col = cuda.blockIdx.x * TILE + tx
    acc = np.float32(0.0)
    for k0 in range(0, a.shape[1], TILE):
        sa[ty, tx] = a[row, k0 + tx] if row < a.shape[0] and k0 + tx < a.shape[1] else np.float32(0.0)
        sb[ty, tx] = b[k0 + ty, col] if k0 + ty < b.shape[0] and col < b.shape[1] else np.float32(0.0)
        cuda.syncthreads()
        for k in range(TILE):
            acc += sa[ty, k] * sb[k, tx]
        cuda.syncthreads()
    if row < c.shape[0] and col < c.shape[1]:
        c[row, col] = acc


@cuda.jit
def transposed_kernel(a_t, b, c):
    sa = cuda.shared.array((TILE, TILE), np.float32)
    sb = cuda.shared.array((TILE, TILE), np.float32)
    ty = cuda.threadIdx.y
    tx = cuda.threadIdx.x
    m = cuda.blockIdx.y * TILE
    n = cuda.blockIdx.x * TILE
    acc = np.float32(0.0)
    for k0 in range(0, a_t.shape[0], TILE):
        sa[ty, tx] = a_t[k0 + ty, m + tx] if k0 + ty < a_t.shape[0] and m + tx < a_t.shape[1] else np.float32(0.0)
        sb[ty, tx] = b[k0 + ty, n + tx] if k0 + ty < b.shape[0] and n + tx < b.shape[1] else np.float32(0.0)
        cuda.syncthreads()
        for k in range(TILE):
            acc += sa[k, ty] * sb[k, tx]
        cuda.syncthreads()
    if m + ty < c.shape[0] and n + tx < c.shape[1]:
        c[m + ty, n + tx] = acc


def matmul(a, b, transposed):
    m, n = a.shape[1 if transposed else 0], b.shape[1]
    c = cuda.device_array((m, n), np.float32)
    kernel = transposed_kernel if transposed else matmul_kernel
    kernel[((n + TILE - 1) // TILE, (m + TILE - 1) // TILE), (TILE, TILE)](a, b, c)
    return c


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: Numba-CUDA-MLIR needs a CUDA device here")
    a, b = data.inputs
    data.check(bench(partial(matmul, **data.params))(cuda.to_device(a), cuda.to_device(b)).copy_to_host())
