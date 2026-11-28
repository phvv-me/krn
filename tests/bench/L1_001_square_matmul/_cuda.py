"""Square matrix product C = A @ B in numba-cuda: one 32 by 32 block per tile of C, the operand tiles staged in shared
memory with a float32 accumulator and ragged edges loaded as zero. The fast_matmul example of numba-cuda's doc tests,
with the K loop in steps of the tile in place of the square grid."""

import numpy as np
import pytest

try:
    from numba_cuda_mlir import cuda
except ImportError:
    from numba import cuda

from kbench import setup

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


def matmul(a, b):
    c = cuda.device_array((a.shape[0], b.shape[1]), np.float32)
    matmul_kernel[((b.shape[1] + TILE - 1) // TILE, (a.shape[0] + TILE - 1) // TILE), (TILE, TILE)](a, b, c)
    cuda.synchronize()
    return c


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: numba-cuda needs a CUDA device here")
    a, b = data.inputs
    data.check(bench(matmul)(cuda.to_device(a), cuda.to_device(b)).copy_to_host())
