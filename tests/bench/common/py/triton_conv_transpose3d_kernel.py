"""Shared by 7 triton versions of the leaderboard."""

import triton
import triton.language as tl
from triton_taps import _taps


@triton.jit
def conv_transpose3d_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    batch,
    in_d,
    in_h,
    in_w,
    out_d,
    out_h,
    out_w,
    phase_d,
    phase_h,
    phase_w,
    KERNEL_D: tl.constexpr,
    KERNEL_H: tl.constexpr,
    KERNEL_W: tl.constexpr,
    STRIDE_D: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_W: tl.constexpr,
    PADDING_D: tl.constexpr,
    PADDING_H: tl.constexpr,
    PADDING_W: tl.constexpr,
    DILATION_D: tl.constexpr,
    DILATION_H: tl.constexpr,
    DILATION_W: tl.constexpr,
    STEP_D: tl.constexpr,
    STEP_H: tl.constexpr,
    STEP_W: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_IN_C: tl.constexpr,
    GROUP_OUT_C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    group = tl.program_id(2) // (STRIDE_D * STRIDE_H * STRIDE_W)
    r_d = tl.program_id(2) // (STRIDE_H * STRIDE_W) % STRIDE_D
    r_h = tl.program_id(2) // STRIDE_W % STRIDE_H
    r_w = tl.program_id(2) % STRIDE_W
    first_d, count_d = _taps(r_d, KERNEL_D, STRIDE_D, PADDING_D, DILATION_D, STEP_D)
    first_h, count_h = _taps(r_h, KERNEL_H, STRIDE_H, PADDING_H, DILATION_H, STEP_H)
    first_w, count_w = _taps(r_w, KERNEL_W, STRIDE_W, PADDING_W, DILATION_W, STEP_W)
    m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    q_w = m % phase_w
    q_h = m // phase_w % phase_h
    q_d = m // phase_w // phase_h % phase_d
    n = m // phase_w // phase_h // phase_d
    oc = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    ic = tl.arange(0, BLOCK_K)
    in_plane = in_d * in_h * in_w
    out_plane = out_d * out_h * out_w
    x_rows = x_ptr + (n * GROUPS + group) * GROUP_IN_C * in_plane
    w_rows = w_ptr + (group * GROUP_IN_C * GROUP_OUT_C + oc) * (KERNEL_D * KERNEL_H * KERNEL_W)
    blocks = tl.cdiv(GROUP_IN_C, BLOCK_K)
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for step in range(count_d * count_h * count_w * blocks):
        tap = step // blocks
        c = step % blocks * BLOCK_K + ic
        t = first_d + tap // (count_h * count_w) * STEP_D
        u = first_h + tap // count_w % count_h * STEP_H
        v = first_w + tap % count_w * STEP_W
        i_d = q_d + (r_d + PADDING_D - t * DILATION_D) // STRIDE_D
        i_h = q_h + (r_h + PADDING_H - u * DILATION_H) // STRIDE_H
        i_w = q_w + (r_w + PADDING_W - v * DILATION_W) // STRIDE_W
        hit = (n < batch) & (i_d >= 0) & (i_d < in_d) & (i_h >= 0) & (i_h < in_h) & (i_w >= 0) & (i_w < in_w)
        b = tl.load(
            x_rows[None, :] + c[:, None] * in_plane + (i_d * in_h + i_h) * in_w + i_w,
            mask=(c < GROUP_IN_C)[:, None] & hit[None, :],
            other=0.0,
        )
        a = tl.load(
            w_rows[:, None]
            + c[None, :] * (GROUP_OUT_C * KERNEL_D * KERNEL_H * KERNEL_W)
            + (t * KERNEL_H + u) * KERNEL_W
            + v,
            mask=(oc < GROUP_OUT_C)[:, None] & (c < GROUP_IN_C)[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc, input_precision="ieee")
    o_d = q_d * STRIDE_D + r_d
    o_h = q_h * STRIDE_H + r_h
    o_w = q_w * STRIDE_W + r_w
    y_rows = y_ptr + (n * GROUPS + group) * GROUP_OUT_C * out_plane + (o_d * out_h + o_h) * out_w + o_w
    inside = (n < batch) & (o_d < out_d) & (o_h < out_h) & (o_w < out_w)
    tl.store(y_rows[None, :] + oc[:, None] * out_plane, acc, mask=(oc < GROUP_OUT_C)[:, None] & inside[None, :])
