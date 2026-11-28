"""KernelBench level 1, problem 6 in Triton: C = A @ B of float32 matrices with a large inner dimension, split over K.

The output has too few tiles to fill the card, so each tile's K range is cut into SPLIT_K slices. The first kernel is
the matmul kernel of the Triton tutorial (python/tutorials/03-matrix-multiplication.py, revision v3.9.0) over one
slice, the output tiles of a slice adjacent in launch order so they share its A and B in L2, writing one float32
partial product per slice; the second sums the partials in slice order (the vector-add tutorial's flat grid), so the
result is deterministic. The dot runs at IEEE float32."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, BLOCK = 128, 128, 32, 64, 1024


@triton.jit
def partial_kernel(
    w_ptr,
    a_ptr,
    b_ptr,
    M,
    N,
    K,
    K_SLICE,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    k_start = split * K_SLICE
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = k_start + tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :].to(tl.int64) * stride_ak
    b_ptrs = b_ptr + offs_k[:, None].to(tl.int64) * stride_bk + offs_bn[None, :] * stride_bn
    k_end = tl.minimum(k_start + K_SLICE, K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(k_end - k_start, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_end - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_end - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    w_ptrs = w_ptr + split.to(tl.int64) * M * N + offs_cm[:, None] * N + offs_cn[None, :]
    tl.store(w_ptrs, acc, mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


@triton.jit
def sum_kernel(c_ptr, w_ptr, size, splits, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, splits):
        total += tl.load(w_ptr + s * size + offsets, mask=mask, other=0.0)
    tl.store(c_ptr + offsets, total, mask=mask)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    (m, k), n = a.shape, b.shape[1]
    k_slice = triton.cdiv(triton.cdiv(k, SPLIT_K), BLOCK_K) * BLOCK_K
    splits = triton.cdiv(k, k_slice)
    w = torch.empty((splits, m, n), device=a.device, dtype=torch.float32)
    c = torch.empty((m, n), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(m, BLOCK_M) * triton.cdiv(n, BLOCK_N), splits)
    partial_kernel[grid](
        w,
        a,
        b,
        m,
        n,
        k,
        k_slice,
        *a.stride(),
        *b.stride(),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=8,
    )
    sum_kernel[(triton.cdiv(m * n, BLOCK),)](c, w, m * n, splits, BLOCK=BLOCK)
    return c


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(matmul)(a, b)))
