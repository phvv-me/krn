"""KernelBench level 1, problem 16 in CuTe DSL: C = A.T @ B in float32 with A stored as (K, M).
One 32 by 32 tile of C per block. The tile of A is read down its storage columns, so the transpose is free.
The tiled GEMM of the CuTe DSL notebooks, with the edge masks added."""

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import from_dlpack
from kbench import setup

TS = 32


@cute.kernel
def matmul_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, m: cutlass.Int32, n: cutlass.Int32, k: cutlass.Int32):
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
            a_val = a[(k_tile + tx) * m + row]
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
def launch_matmul(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, m: cutlass.Int32, n: cutlass.Int32, k: cutlass.Int32):
    matmul_kernel(a, b, c, m, n, k).launch(grid=((n + TS - 1) // TS, (m + TS - 1) // TS, 1), block=(TS, TS, 1))


def transposed_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    c = torch.empty(a.shape[1], b.shape[1], dtype=a.dtype, device=a.device)
    launch_matmul(
        from_dlpack(a.view(-1)), from_dlpack(b.view(-1)), from_dlpack(c.view(-1)), a.shape[1], b.shape[1], a.shape[0]
    )
    torch.cuda.synchronize()
    return c


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: CuTe DSL needs a CUDA device here")
    a, b = data.inputs
    data.check(
        bench(transposed_matmul)(torch.as_tensor(a, device="cuda"), torch.as_tensor(b, device="cuda")).cpu().numpy()
    )
