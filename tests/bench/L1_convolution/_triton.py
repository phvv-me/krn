"""KernelBench level 1, the forward convolutions in Triton: implicit GEMM, the formulation of Inductor's Triton
convolution templates (torch/_inductor/kernel/conv.py, torch 2.15.0), one kernel a rank.

The output channels and the output positions are the GEMM's two axes and the input channels times the kernel taps its
K; each tile is gathered from the input at its tap's dilated offset and masked at the edges, never written out as an
im2col buffer. The 1-D kernel is the template cut to one spatial axis and transposed (y^T = W X), about 5 times faster
than the untransposed one on the RTX 5080, with the fastest of 9 tiles tried. The dots are IEEE float32
(input_precision="ieee"), never TF32. A 2-D or 3-D step takes 8 taps, 3 to 20% faster than 16 on Thor, and 16 under
TLX, whose dots take no fewer. A transposed convolution has no Triton version: Inductor's transposed template
serves 2-D only and never runs on CUDA."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy
from triton_conv2d_kernel import conv2d_kernel

BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 16
TAPS = 16 if triton.__version__.endswith("+fb") else 8

type Taps = tuple[int, ...]


@triton.jit
def conv1d_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    in_c,
    length,
    out_c,
    out_len,
    KERNEL: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    DILATION: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    oc = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    sample, group = tl.program_id(2) // GROUPS, tl.program_id(2) % GROUPS
    group_in, group_out = in_c // GROUPS, out_c // GROUPS
    x_base = x_ptr + (sample * in_c + group * group_in).to(tl.int64) * length
    w_rows = w_ptr + (group * group_out + oc) * group_in * KERNEL
    in_rows = oc < group_out
    in_cols = position < out_len
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    blocks = tl.cdiv(group_in, BLOCK_K)
    for tk in range(KERNEL * blocks):
        tap, c = tk // blocks, (tk % blocks) * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(w_rows[:, None] + c[None, :] * KERNEL + tap, mask=in_rows[:, None] & (c < group_in)[None, :])
        i = position * STRIDE - PADDING + tap * DILATION
        inside = in_cols & (i >= 0) & (i < length)
        b = tl.load(
            x_base + c[:, None] * length + i[None, :], mask=(c < group_in)[:, None] & inside[None, :], other=0.0
        )
        acc = tl.dot(a, b, acc, input_precision="ieee")
    y = y_ptr + ((sample * out_c + group * group_out + oc).to(tl.int64) * out_len)[:, None] + position[None, :]
    tl.store(y, acc, mask=in_rows[:, None] & in_cols[None, :])


def conv1d(x: torch.Tensor, w: torch.Tensor, stride: Taps, padding: Taps, dilation: Taps) -> torch.Tensor:
    batch, in_c, length = x.shape
    out_c, _, kernel = w.shape
    out_len = (length + 2 * padding[0] - dilation[0] * (kernel - 1) - 1) // stride[0] + 1
    y = x.new_empty(batch, out_c, out_len)
    grid = (triton.cdiv(out_len, BLOCK_N), triton.cdiv(out_c, BLOCK_M), batch)
    conv1d_kernel[grid](
        y,
        x,
        w,
        in_c,
        length,
        out_c,
        out_len,
        kernel,
        stride[0],
        padding[0],
        dilation[0],
        1,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps=8,
        num_stages=3,
    )
    return y


def conv2d(x: torch.Tensor, w: torch.Tensor, stride: Taps, padding: Taps, dilation: Taps) -> torch.Tensor:
    batch, _, *in_hw = x.shape
    out_c, group_in_c, *kernel = w.shape
    out_hw = [
        (size + 2 * pad - dil * (k - 1) - 1) // st + 1
        for size, pad, dil, k, st in zip(in_hw, padding, dilation, kernel, stride, strict=True)
    ]
    y = torch.empty((batch, out_c, *out_hw), device=x.device, dtype=x.dtype)
    block_n = min(128, max(16, triton.next_power_of_2(out_c)))
    block_m = 256 if block_n <= 64 else 64
    positions = batch * out_hw[0] * out_hw[1]
    grid = (triton.cdiv(positions, block_m), triton.cdiv(out_c, block_n), 1)
    conv2d_kernel[grid](
        y,
        x,
        w,
        y.stride(),
        x.stride(),
        tuple(in_hw),
        tuple(out_hw),
        positions,
        group_in_c,
        out_c,
        KERNEL=tuple(kernel),
        STRIDE=stride,
        PADDING=padding,
        DILATION=dilation,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=TAPS,
        num_warps=4,
        num_stages=3,
    )
    return y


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


def conv3d(x: torch.Tensor, w: torch.Tensor, stride: Taps, padding: Taps, dilation: Taps) -> torch.Tensor:
    batch, _, *in_dhw = x.shape
    out_c, group_in_c, *kernel = w.shape
    out_dhw = [
        (size + 2 * pad - dil * (k - 1) - 1) // st + 1
        for size, pad, dil, k, st in zip(in_dhw, padding, dilation, kernel, stride, strict=True)
    ]
    y = torch.empty((batch, out_c, *out_dhw), device=x.device, dtype=x.dtype)
    block_n = min(128, max(16, triton.next_power_of_2(out_c)))
    block_m = 256 if block_n <= 64 else 64
    positions = batch * out_dhw[0] * out_dhw[1] * out_dhw[2]
    grid = (triton.cdiv(positions, block_m), triton.cdiv(out_c, block_n), 1)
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
        out_c,
        KERNEL=tuple(kernel),
        STRIDE=stride,
        PADDING=padding,
        DILATION=dilation,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=TAPS,
        num_warps=4,
        num_stages=3,
    )
    return y


LAUNCH = {1: conv1d, 2: conv2d, 3: conv3d}
WINDOW = (("stride", 1), ("padding", 0), ("dilation", 1))


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    if data.params.get("transposed"):
        pytest.skip("unsupported: Inductor has no transposed convolution template that runs on CUDA")
    if data.params.get("depthwise") or data.params.get("groups", 1) != 1:
        pytest.skip("unsupported: this adaptation of Inductor's templates is of one group")
    x, w = (hold(v, "cuda") for v in data.inputs)
    rank = x.ndim - 2
    stride, padding, dilation = (
        tuple(value) if isinstance(value := data.params.get(name, default), list) else (value,) * rank
        for name, default in WINDOW
    )
    data.check(to_numpy(bench(LAUNCH[rank])(x, w, stride, padding, dilation)))
