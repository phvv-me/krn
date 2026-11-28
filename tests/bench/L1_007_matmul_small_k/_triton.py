"""KernelBench level 1, problem 7 in Triton: C = A @ B of float32 matrices with a small inner dimension.

The matmul kernel of the Triton tutorial (python/tutorials/03-matrix-multiplication.py, revision v3.9.0) with one
fixed 128 by 128 by 32 tile, grouped program order for L2 reuse, K masked at its edge and the dot at IEEE float32. K is
short (64 at kb), so each tile takes two K steps and the output write is the cost. The family template's single K
step, one dot 64 wide, ran 3.4 times slower than these two on the RTX 4090 (2026-11-24)."""

import pytest
import torch
import triton
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy
from triton_matmul_kernel import matmul_kernel

BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M = 128, 128, 32, 8


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    (m, k), n = a.shape, b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(m, BLOCK_M) * triton.cdiv(n, BLOCK_N),)
    matmul_kernel[grid](
        c,
        a,
        b,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *c.stride(),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=GROUP_M,
        num_warps=8,
    )
    return c


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(matmul)(a, b)))
