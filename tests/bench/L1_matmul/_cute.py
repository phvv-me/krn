"""C = A @ B and C = A.T @ B in CuTe DSL in float32, one 32 by 32 tile of C per block. Each block stages a tile of A and
of B in shared memory, zero padding the ragged edges, and accumulates the tiles in order; a tile of A stored as (K, M)
is read down its storage columns. The tiled GEMM of the CuTe DSL notebooks, with the edge masks added."""

from functools import partial

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import from_dlpack
from kbench import setup

TS = 32


@cute.kernel
def matmul_kernel(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    transposed: cutlass.Constexpr,
):
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    a_smem = cutlass.Array(cutlass.Float32, (TS, TS), space=cutlass.AddressSpace.smem)
    b_smem = cutlass.Array(cutlass.Float32, (TS, TS), space=cutlass.AddressSpace.smem)
    row = by * TS + ty
    col = bx * TS + tx
    acc = cutlass.Float32(0.0)
    for k_tile in range(0, k, TS):
        a_val = cutlass.Float32(0.0)
        if row < m and k_tile + tx < k:
            a_val = a[(k_tile + tx) * m + row] if transposed else a[row * k + k_tile + tx]
        b_val = cutlass.Float32(0.0)
        if k_tile + ty < k and col < n:
            b_val = b[(k_tile + ty) * n + col]
        a_smem[ty, tx] = a_val
        b_smem[ty, tx] = b_val
        cute.arch.barrier()
        for kk in range(TS):
            acc += a_smem[ty, kk] * b_smem[kk, tx]
        cute.arch.barrier()
    if row < m and col < n:
        c[row * n + col] = acc


@cute.jit
def launch_matmul(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    transposed: cutlass.Constexpr,
):
    matmul_kernel(a, b, c, m, n, k, transposed).launch(
        grid=((n + TS - 1) // TS, (m + TS - 1) // TS, 1), block=(TS, TS, 1)
    )


def matmul(a: torch.Tensor, b: torch.Tensor, transposed: bool) -> torch.Tensor:
    m, k = a.shape[::-1] if transposed else a.shape
    c = torch.empty(m, b.shape[1], dtype=a.dtype, device=a.device)
    flat = (from_dlpack(x.view(-1)) for x in (a, b, c))
    launch_matmul(*flat, m, b.shape[1], k, transposed)
    return c


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: CuTe DSL needs a CUDA device here")
    a, b = (torch.as_tensor(x, device="cuda") for x in data.inputs)
    data.check(bench(partial(matmul, **data.params))(a, b).cpu().numpy())
