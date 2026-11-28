"""KernelBench level 1, problem 66 in Triton: a 3D convolution, kernel 3 x 5 x 7, stride 1, no padding, one group.

Implicit GEMM after Inductor's convolution3d template (torch/_inductor/kernel/conv.py, torch 2.15.0+cu132): output
positions (batch, depth, row, column) as M, output channels as N, one group per program along the grid's third axis.
K is the flat (input channel, kernel depth, row, column) index, the weights' own row layout, so a 3-channel input fills
every K step instead of padding each tap's channels to a block; each A tile is gathered from the input at the strided,
padded and dilated positions, out-of-volume taps masked to zero, never an im2col buffer. A program holds its tile as
channels by positions (W times A transposed), so the gathers and the stores run along the input's and the output's
contiguous columns, which the template's positions-by-channels tile strides across on NCDHW (4.2 times slower at the
2D L1_063 on the RTX 4090). Tiles of 256 or 64 positions by up to 128 channels, K in steps of 8, 4 warps; IEEE float32
products."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, DILATION, GROUPS = (1, 1, 1), (0, 0, 0), (1, 1, 1), 1


@triton.jit
def conv3d_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    y_stride,
    x_stride,
    in_dhw: tl.constexpr,
    out_dhw: tl.constexpr,
    positions,
    group_in_c,
    group_out_c,
    KERNEL: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    DILATION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    group = tl.program_id(2)
    m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    col = (m % out_dhw[2]).to(tl.int32)
    row = (m // out_dhw[2] % out_dhw[1]).to(tl.int32)
    depth = (m // (out_dhw[1] * out_dhw[2]) % out_dhw[0]).to(tl.int32)
    n = m // (out_dhw[0] * out_dhw[1] * out_dhw[2])
    front = depth * STRIDE[0] - PADDING[0]
    top = row * STRIDE[1] - PADDING[1]
    left = col * STRIDE[2] - PADDING[2]
    x_rows = x_ptr + n * x_stride[0] + group * group_in_c * x_stride[1]
    x_rows += front * x_stride[2] + top * x_stride[3] + left * x_stride[4]
    taps: tl.constexpr = KERNEL[0] * KERNEL[1] * KERNEL[2]
    k_total = group_in_c * taps
    w_cols = w_ptr + (group * group_out_c + c) * k_total
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, k_total, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        tap = k % taps
        s = tap // (KERNEL[1] * KERNEL[2]) * DILATION[0]
        u = tap // KERNEL[2] % KERNEL[1] * DILATION[1]
        v = tap % KERNEL[2] * DILATION[2]
        h = s[:, None] + front[None, :]
        i = u[:, None] + top[None, :]
        j = v[:, None] + left[None, :]
        inside = (k < k_total)[:, None] & (m < positions)[None, :] & (h >= 0) & (h < in_dhw[0])
        inside &= (i >= 0) & (i < in_dhw[1]) & (j >= 0) & (j < in_dhw[2])
        k_offset = k // taps * x_stride[1] + s * x_stride[2] + u * x_stride[3] + v * x_stride[4]
        a = tl.load(k_offset[:, None] + x_rows[None, :], inside, 0.0)
        b = tl.load(w_cols[:, None] + k[None, :], (c < group_out_c)[:, None] & (k < k_total)[None, :], 0.0)
        acc = tl.dot(b, a, acc, input_precision="ieee")
    y = y_ptr + ((group * group_out_c + c) * y_stride[1])[:, None]
    y += (n * y_stride[0] + depth * y_stride[2] + row * y_stride[3] + col * y_stride[4])[None, :]
    tl.store(y, acc, (c < group_out_c)[:, None] & (m < positions)[None, :])


def conv3d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, _, *in_dhw = x.shape
    out_c, group_in_c, *kernel = w.shape
    out_dhw = [
        (size + 2 * pad - dil * (k - 1) - 1) // st + 1
        for size, pad, dil, k, st in zip(in_dhw, PADDING, DILATION, kernel, STRIDE, strict=True)
    ]
    y = torch.empty((batch, out_c, *out_dhw), device=x.device, dtype=x.dtype)
    group_out_c = out_c // GROUPS
    block_n = min(128, max(16, triton.next_power_of_2(group_out_c)))
    block_m = 256 if block_n <= 64 else 64
    positions = batch * out_dhw[0] * out_dhw[1] * out_dhw[2]
    grid = (triton.cdiv(positions, block_m), triton.cdiv(group_out_c, block_n), GROUPS)
    conv3d_kernel[grid](
        y,
        x,
        w,
        y.stride(),
        x.stride(),
        tuple(in_dhw),
        tuple(out_dhw),
        positions,
        group_in_c,
        group_out_c,
        KERNEL=tuple(kernel),
        STRIDE=STRIDE,
        PADDING=PADDING,
        DILATION=DILATION,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=8,
        num_warps=4,
        num_stages=3,
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    x, w = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(conv3d)(x, w)))
