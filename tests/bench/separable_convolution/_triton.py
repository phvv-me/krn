"""KernelBench level 1, problem 87 in Triton: a pointwise 2-D convolution, a 1 by 1 kernel, no bias.

A plain GEMM over channels at every pixel: for each sample, y[n] (out channels by pixels) = w (out channels by in
channels) @ x[n] (in channels by pixels), the weights shared by every sample. The matmul kernel of the Triton tutorial
(python/tutorials/03-matrix-multiplication.py, revision 58c0b9ae) with one fixed 128 by 128 by 32 tile, grouped program
order, K masked at its edge, and the sample as the grid's second axis with int64 sample offsets. The dots are IEEE
float32 (input_precision="ieee"), never TF32."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M = 128, 128, 32, 8


@triton.jit
def pointwise_kernel(
    y_ptr,
    w_ptr,
    x_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    sample = tl.program_id(1).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = w_ptr + offs_am[:, None] * K + offs_k[None, :]
    b_ptrs = x_ptr + sample * K * N + offs_k[:, None] * N + offs_bn[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    y_ptrs = y_ptr + sample * M * N + offs_cm[:, None] * N + offs_cn[None, :]
    tl.store(y_ptrs, acc, mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


def pointwise_conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, in_c, height, width = x.shape
    out_c = w.shape[0]
    pixels = height * width
    y = x.new_empty(batch, out_c, height, width)
    grid = (triton.cdiv(out_c, BLOCK_M) * triton.cdiv(pixels, BLOCK_N), batch)
    pointwise_kernel[grid](y, w, x, out_c, pixels, in_c, BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps=8, num_stages=2)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    x, w = data.inputs
    data.check(to_numpy(bench(pointwise_conv2d)(hold(x, "cuda"), hold(w, "cuda"))))
