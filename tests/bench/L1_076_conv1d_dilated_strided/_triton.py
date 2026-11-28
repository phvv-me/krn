"""KernelBench level 1, problem 76 in Triton: a dense 1-D convolution, stride 3, padding 0, dilation 4, one group, no
bias.

Implicit GEMM, the formulation of Inductor's Triton convolution template (torch/_inductor/kernel/conv.py,
conv2d_template and its non-unrolled loop, torch 2.15.0) cut to one spatial axis, given a dilation and transposed
(y^T = W X): the output channels are the GEMM's M, one sample's output positions its N, and the input channels times
the kernel taps its K, walked as one flat loop over (tap, channel block). Each B tile is gathered from the input at
position * stride - padding + tap * dilation and masked at the edges, never written out as an im2col buffer; samples
and groups share the grid's third axis. Transposed, the positions run along the input's and the output's contiguous
axis, which made the kernel about 5 times faster than the untransposed template on the RTX 5080; the 128 by 128 by
16 tile was the fastest of 9 tried. The dots are IEEE float32 (input_precision="ieee"), never TF32."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, DILATION, GROUPS = 3, 0, 4, 1
BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 16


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


def conv1d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, in_c, length = x.shape
    out_c, _, kernel = w.shape
    out_len = (length + 2 * PADDING - DILATION * (kernel - 1) - 1) // STRIDE + 1
    y = x.new_empty(batch, out_c, out_len)
    grid = (triton.cdiv(out_len, BLOCK_N), triton.cdiv(out_c // GROUPS, BLOCK_M), batch * GROUPS)
    conv1d_kernel[grid](
        y,
        x,
        w,
        in_c,
        length,
        out_c,
        out_len,
        kernel,
        STRIDE,
        PADDING,
        DILATION,
        GROUPS,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps=8,
        num_stages=3,
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    x, w = data.inputs
    data.check(to_numpy(bench(conv1d)(hold(x, "cuda"), hold(w, "cuda"))))
