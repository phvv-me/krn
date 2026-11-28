"""KernelBench level 1, problem 72 in Triton: a 3D transposed convolution, stride 2, padding (1, 2, 3),
output padding 1, dilation 1, 4 groups, no bias.

An implicit GEMM after Inductor's Triton templates in torch 2.15.0+cu132 (torch/_inductor/kernel/conv.py, whose
ConvTranspose2d choice is templates/triton_conv2d_bwd_input.py.jinja), carried to three dimensions: output positions by
output channels as M and N, input channels by kernel taps as K, each tile of the input gathered at the stride, padding
and dilation offsets with the edges masked, groups on the grid's third axis, and one flat loop over taps and channel
blocks as in conv3d_template. Each program owns one stride phase, the output positions of one residue modulo the
stride, so the taps that reach it step by stride / gcd(stride, dilation) from the first one and the loop visits only
those, never a tap that misses it. The product is computed transposed, out[N, M] = w[N, K] @ x[K, M], so the gathers
run along the contiguous width. float32 dots at IEEE precision; int64 offsets.

Tiles: 128 output positions by the group's output channels rounded up to a power of two within 16 to 64, by 8
input channels; 4 warps, 3 stages; no autotuning.

A stride above 1 makes the stores step by the stride along the width, and the channel tile's floor of 16 leaves rows
idle where a group has fewer output channels (half of them at L1_072 and L1_073 kb). torch 2.15 runs Inductor's
transposed template only for 2-D convolutions and never on CUDA (conv.py, disable_triton_conv_bwd), so torch.compile's
CUDA rows here are cuDNN's."""

import math

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 2, 2), (1, 2, 3), (1, 1, 1), (1, 1, 1), 4
BLOCK_M, BLOCK_N, BLOCK_K = 128, 64, 8


@triton.jit
def _taps(
    r, KERNEL: tl.constexpr, STRIDE: tl.constexpr, PADDING: tl.constexpr, DILATION: tl.constexpr, STEP: tl.constexpr
):
    """The first kernel tap that reaches output phase `r` along one axis, and how many do: taps u with
    (r + padding - u * dilation) divisible by the stride recur every STEP = stride / gcd(stride, dilation)."""
    first = 0
    found = 0
    for j in tl.static_range(STEP):
        hit = ((r + PADDING - j * DILATION) % STRIDE == 0).to(tl.int32)
        first += j * hit
        found += hit
    return first, found * tl.maximum(KERNEL - first + STEP - 1, 0) // STEP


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


def conv_transpose3d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, in_c, *size = x.shape
    group_in_c, group_out_c, *kernel = in_c // GROUPS, *w.shape[1:]
    out = [
        (i - 1) * s - 2 * p + d * (k - 1) + op + 1
        for i, s, p, d, k, op in zip(size, STRIDE, PADDING, DILATION, kernel, OUTPUT_PADDING, strict=True)
    ]
    phase = [triton.cdiv(o, s) for o, s in zip(out, STRIDE, strict=True)]
    step = [s // math.gcd(s, d) for s, d in zip(STRIDE, DILATION, strict=True)]
    y = x.new_empty(batch, GROUPS * group_out_c, *out)
    block_n = min(BLOCK_N, max(triton.next_power_of_2(group_out_c), 16))
    grid = (
        triton.cdiv(batch * math.prod(phase), BLOCK_M),
        triton.cdiv(group_out_c, block_n),
        GROUPS * math.prod(STRIDE),
    )
    conv_transpose3d_kernel[grid](
        y,
        x,
        w,
        batch,
        *size,
        *out,
        *phase,
        *kernel,
        *STRIDE,
        *PADDING,
        *DILATION,
        *step,
        GROUPS,
        group_in_c,
        group_out_c,
        BLOCK_M=BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    x, w = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(conv_transpose3d)(x, w)))
