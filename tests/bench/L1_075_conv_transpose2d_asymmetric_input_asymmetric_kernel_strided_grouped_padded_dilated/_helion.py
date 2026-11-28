"""KernelBench level 1, problem 75 in Helion: a 2D transposed convolution, stride (2, 3), padding (1, 2),
output padding 0, dilation (2, 1), 4 groups, no bias.

The implicit GEMM of Inductor's Triton templates in torch 2.15.0+cu132 (torch/_inductor/kernel/conv.py, whose
ConvTranspose2d choice is templates/triton_conv2d_bwd_input.py.jinja) in the tile form of Helion's examples/matmul.py
(revision bfa02d4f): hl.tile over (group and stride phase, output positions of that phase, output channels), and for
each kernel tap that reaches the phase an hl.load gathering input channels by output positions at the stride, padding
and dilation offsets with the edges masked, then torch.addmm of the tap's weights into out[N, M]; taps that miss the
phase are skipped. dot_precision ieee, FMA contraction off; no autotuning.

Tiles: a fixed Config of 128 output positions by BLOCK_N output channels (the folder's kb output channels per
group rounded up to a power of two within 16 to 64) by 8 input channels; 4 warps, 3 stages.

BLOCK_N is fixed from kb, so at small, where a group has fewer output channels, more of the tile is masked than in the
Triton version, which picks its tile per shape; those rows are launch-bound."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 3), (1, 2), (0, 0), (2, 1), 4
BLOCK_M, BLOCK_N, BLOCK_K = 128, 16, 8


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    config=helion.Config(
        block_sizes=[1, BLOCK_M, BLOCK_N, BLOCK_K], num_warps=4, num_stages=3, _triton_config_enable_fp_fusion=False
    ),
)
def conv_transpose2d_kernel(
    x: torch.Tensor,
    w: torch.Tensor,
    out_h: int,
    out_w: int,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
    padding_h: hl.constexpr,
    padding_w: hl.constexpr,
    dilation_h: hl.constexpr,
    dilation_w: hl.constexpr,
) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    batch, groups, group_in_c, in_h, in_w = x.size()
    _, _, group_out_c, kernel_h, kernel_w = w.size()
    phase_h, phase_w = (out_h + stride_h - 1) // stride_h, (out_w + stride_w - 1) // stride_w
    y = torch.empty([batch, groups, group_out_c, out_h, out_w], dtype=x.dtype, device=x.device)
    flat_x, flat_y = x.view(-1), y.view(-1)
    for tile_p, tile_m, tile_n in hl.tile([groups * stride_h * stride_w, batch * phase_h * phase_w, group_out_c]):
        group = tile_p.begin // (stride_h * stride_w)
        r_h = tile_p.begin // stride_w % stride_h
        r_w = tile_p.begin % stride_w
        q_w = tile_m.index % phase_w
        q_h = tile_m.index // phase_w % phase_h
        n = tile_m.index // (phase_w * phase_h)
        x_rows = (n * groups + group) * group_in_c * in_h * in_w
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for u in hl.grid(kernel_h):
            e_h = r_h + padding_h - u * dilation_h
            if e_h % stride_h == 0:
                i_h = q_h + e_h // stride_h
                for v in hl.grid(kernel_w):
                    e_w = r_w + padding_w - v * dilation_w
                    if e_w % stride_w == 0:
                        i_w = q_w + e_w // stride_w
                        hit = (n < batch) & (i_h >= 0) & (i_h < in_h) & (i_w >= 0) & (i_w < in_w)
                        rows = x_rows + i_h * in_w + i_w
                        for tile_k in hl.tile(group_in_c):
                            index = rows[None, :] + tile_k.index[:, None] * (in_h * in_w)
                            b = hl.load(flat_x, [index], extra_mask=(tile_k.index < group_in_c)[:, None] & hit[None, :])
                            acc = torch.addmm(acc, w[group, tile_k, tile_n, u, v].T, b)
        o_h = q_h * stride_h + r_h
        o_w = q_w * stride_w + r_w
        y_rows = (n * groups + group) * group_out_c * out_h * out_w + o_h * out_w + o_w
        index = y_rows[None, :] + tile_n.index[:, None] * (out_h * out_w)
        inside = (n < batch) & (o_h < out_h) & (o_w < out_w)
        hl.store(flat_y, [index], acc, extra_mask=(tile_n.index < group_out_c)[:, None] & inside[None, :])
    return y


def conv_transpose2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, in_c, *size = x.shape
    out = [
        (i - 1) * s - 2 * p + d * (k - 1) + op + 1
        for i, s, p, d, k, op in zip(size, STRIDE, PADDING, DILATION, w.shape[2:], OUTPUT_PADDING, strict=True)
    ]
    y = conv_transpose2d_kernel(
        x.view(batch, GROUPS, in_c // GROUPS, *size),
        w.view(GROUPS, in_c // GROUPS, *w.shape[1:]),
        *out,
        *STRIDE,
        *PADDING,
        *DILATION,
    )
    return y.view(batch, -1, *out)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    x, w = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(conv_transpose2d)(x, w)))
