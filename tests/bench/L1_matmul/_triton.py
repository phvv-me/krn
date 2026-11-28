"""KernelBench level 1, the products of a matrix in Triton, for the problems that are the product of two
matrices, leading axes of A flattened into rows.

The matmul kernel of the Triton tutorial (python/tutorials/03-matrix-multiplication.py, revision v3.9.0) with one
fixed 128 by 128 by 32 tile, grouped program order for L2 reuse, K masked at its edge and the dot at IEEE float32."""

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


def leading(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return matmul(a.view(-1, a.shape[-1]), b).view(*a.shape[:-1], b.shape[1])


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    if data.params or len(data.inputs) != 2 or data.inputs[1].ndim != 2:
        pytest.skip("unsupported: Triton publishes the product of two matrices, and this problem is another product")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(leading)(a, b)))
