"""C = A.T @ B in numba-cuda with A stored as (K, M): each tile of A is loaded along M so the global reads stay
coalesced, and the block reads the staged tile through its transpose. The fast_matmul example of numba-cuda's doc
tests with the operand read as its transpose."""

import numpy as np
import pytest

try:
    from numba_cuda_mlir import cuda
except ImportError:
    from numba import cuda

from kbench import setup

TILE = 32


@cuda.jit
def matmul_at_kernel(a_t, b, c):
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


def matmul_at(a_t, b):
    c = cuda.device_array((a_t.shape[1], b.shape[1]), np.float32)
    matmul_at_kernel[((b.shape[1] + TILE - 1) // TILE, (a_t.shape[1] + TILE - 1) // TILE), (TILE, TILE)](a_t, b, c)
    cuda.synchronize()
    return c


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    a_t, b = data.inputs
    data.check(bench(matmul_at)(cuda.to_device(a_t), cuda.to_device(b)).copy_to_host())
