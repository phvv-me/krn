"""Shared by 6 triton versions of the leaderboard."""

import triton
import triton.language as tl


@triton.jit
def conv2d_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    y_stride,
    x_stride,
    in_hw: tl.constexpr,
    out_hw: tl.constexpr,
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
    col = (m % out_hw[1]).to(tl.int32)
    row = (m // out_hw[1] % out_hw[0]).to(tl.int32)
    n = m // (out_hw[0] * out_hw[1])
    top = row * STRIDE[0] - PADDING[0]
    left = col * STRIDE[1] - PADDING[1]
    x_rows = x_ptr + n * x_stride[0] + group * group_in_c * x_stride[1]
    x_rows += top * x_stride[2] + left * x_stride[3]
    taps: tl.constexpr = KERNEL[0] * KERNEL[1]
    k_total = group_in_c * taps
    w_cols = w_ptr + (group * group_out_c + c) * k_total
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, k_total, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        tap = k % taps
        u = tap // KERNEL[1] * DILATION[0]
        v = tap % KERNEL[1] * DILATION[1]
        i = u[:, None] + top[None, :]
        j = v[:, None] + left[None, :]
        inside = (k < k_total)[:, None] & (m < positions)[None, :]
        inside &= (i >= 0) & (i < in_hw[0]) & (j >= 0) & (j < in_hw[1])
        k_offset = k // taps * x_stride[1] + u * x_stride[2] + v * x_stride[3]
        a = tl.load(k_offset[:, None] + x_rows[None, :], inside, 0.0)
        b = tl.load(w_cols[:, None] + k[None, :], (c < group_out_c)[:, None] & (k < k_total)[None, :], 0.0)
        acc = tl.dot(b, a, acc, input_precision="ieee")
    y = y_ptr + ((group * group_out_c + c) * y_stride[1])[:, None]
    y += (n * y_stride[0] + row * y_stride[2] + col * y_stride[3])[None, :]
    tl.store(y, acc, (c < group_out_c)[:, None] & (m < positions)[None, :])
