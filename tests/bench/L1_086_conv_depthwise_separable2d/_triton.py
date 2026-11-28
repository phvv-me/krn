"""KernelBench level 1, problem 86 in Triton: a depthwise-separable 2-D convolution, a depthwise 3 by 3 stage with
stride 1 and padding 1, then a pointwise 1 by 1 stage to the output channels, no bias; two kernels.

The depthwise stage is a direct stencil, bandwidth-bound: the masked block of the Triton vector-add tutorial
(python/tutorials/01-vector-add.py, revision 58c0b9ae) laid over each (batch, channel) plane as tiles of 2 rows by
512 columns, the taps unrolled with tl.static_range and the padding taps masked to zero. The pointwise stage is a GEMM
over channels at every pixel, the matmul kernel of the tutorial (python/tutorials/03-matrix-multiplication.py, same
revision) with a fixed 128 by 128 by 32 tile, grouped program order and the sample as the grid's second axis. The dots
are IEEE float32 (input_precision="ieee"), never TF32."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

PADDING = 1
BLOCK_H, BLOCK_W = 2, 512
BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M = 128, 128, 32, 8


@triton.jit
def depthwise_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    channels,
    height,
    width,
    KERNEL: tl.constexpr,
    PADDING: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    plane = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    cols = tl.program_id(2) * BLOCK_W + tl.arange(0, BLOCK_W)
    base = x_ptr + plane * height * width
    taps = w_ptr + (plane % channels) * KERNEL * KERNEL
    acc = tl.zeros([BLOCK_H, BLOCK_W], dtype=tl.float32)
    for u in tl.static_range(KERNEL):
        i = rows - PADDING + u
        row_inside = (i >= 0) & (i < height)
        for v in tl.static_range(KERNEL):
            j = cols - PADDING + v
            mask = row_inside[:, None] & ((j >= 0) & (j < width))[None, :]
            tap = tl.load(base + i[:, None] * width + j[None, :], mask=mask, other=0.0)
            acc += tap * tl.load(taps + u * KERNEL + v)
    inside = (rows < height)[:, None] & (cols < width)[None, :]
    tl.store(y_ptr + plane * height * width + rows[:, None] * width + cols[None, :], acc, mask=inside)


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


def depthwise_separable(x: torch.Tensor, depthwise: torch.Tensor, pointwise: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    out_c = pointwise.shape[0]
    mid = torch.empty_like(x)
    block_w = min(triton.next_power_of_2(width), BLOCK_W)
    grid = (batch * channels, triton.cdiv(height, BLOCK_H), triton.cdiv(width, block_w))
    depthwise_kernel[grid](mid, x, depthwise, channels, height, width, depthwise.shape[2], PADDING, BLOCK_H, block_w)
    y = x.new_empty(batch, out_c, height, width)
    pixels = height * width
    grid = (triton.cdiv(out_c, BLOCK_M) * triton.cdiv(pixels, BLOCK_N), batch)
    pointwise_kernel[grid](
        y, pointwise, mid, out_c, pixels, channels, BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps=8, num_stages=2
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    x, depthwise, pointwise = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(depthwise_separable)(x, depthwise, pointwise)))
