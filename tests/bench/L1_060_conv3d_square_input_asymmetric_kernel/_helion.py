"""KernelBench level 1, problem 60 in Helion: a 3D convolution, kernel 3 x 5 x 7, stride 1, no padding, one group.

Implicit GEMM after Inductor's convolution3d template (torch/_inductor/kernel/conv.py, torch 2.15.0+cu132) in the tile
form of Helion's examples/matmul.py (revision bfa02d4f): hl.tile over the samples, the groups, the output channels and
the output positions, each tile of channels times positions a GEMM whose K is the flat (input channel, kernel depth,
row, column) index, the weights' own row layout. Each A tile is an hl.load gathered from the flat input at the strided,
padded and dilated positions, out-of-volume taps masked to zero, never an im2col buffer, and torch.addmm takes it with
the weights' tile at IEEE precision, channels by positions so the gathers and the stores run along contiguous columns.
A fixed Config of 64 channels by 256 positions by 8 of K (at small, with 4 output channels, most of a
tile is masked; those rows are launch-bound), 4 warps, 3 stages; FMA contraction off; Helion picks int64
indices where the output passes 2**31 entries."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, DILATION, GROUPS = (1, 1, 1), (0, 0, 0), (1, 1, 1), 1


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    config=helion.Config(block_sizes=[64, 256, 8], num_warps=4, num_stages=3, _triton_config_enable_fp_fusion=False),
)
def conv3d_kernel(
    y: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    out_h: hl.constexpr,
    out_w: hl.constexpr,
    kernel_h: hl.constexpr,
    kernel_w: hl.constexpr,
    stride_d: hl.constexpr,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
    padding_d: hl.constexpr,
    padding_h: hl.constexpr,
    padding_w: hl.constexpr,
    dilation_d: hl.constexpr,
    dilation_h: hl.constexpr,
    dilation_w: hl.constexpr,
) -> torch.Tensor:
    """y: output (batch, groups, group_out_c, out_d * out_h * out_w); x: contiguous input; w: weights (groups,
    group_out_c, K)."""
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    batch, groups, group_out_c, positions = y.size()
    _, in_c, in_d, in_h, in_w = x.size()
    k_total = w.size(2)
    taps = k_total // (in_c // groups)
    flat = x.view(-1)
    for tile_b, tile_g, tile_n, tile_p in hl.tile(
        [batch, groups, group_out_c, positions], block_size=[1, 1, None, None]
    ):
        front = tile_p.index // (out_h * out_w) * stride_d - padding_d
        top = tile_p.index // out_w % out_h * stride_h - padding_h
        left = tile_p.index % out_w * stride_w - padding_w
        base = (tile_b.begin * in_c + tile_g.begin * (in_c // groups)) * (in_d * in_h * in_w)
        base = base + (front * in_h + top) * in_w + left
        acc = hl.zeros([tile_n, tile_p], dtype=torch.float32)
        for tile_k in hl.tile(k_total):
            tap = tile_k.index % taps
            s = tap // (kernel_h * kernel_w) * dilation_d
            u = tap // kernel_w % kernel_h * dilation_h
            v = tap % kernel_w * dilation_w
            h = s[:, None] + front[None, :]
            i = u[:, None] + top[None, :]
            j = v[:, None] + left[None, :]
            inside = (
                (h >= 0)
                & (h < in_d)
                & (i >= 0)
                & (i < in_h)
                & (j >= 0)
                & (j < in_w)
                & (tile_k.index < k_total)[:, None]
            )
            offset = ((tile_k.index // taps * in_d + s) * in_h + u) * in_w + v
            gathered = hl.load(flat, [offset[:, None] + base[None, :]], extra_mask=inside)
            acc = torch.addmm(acc, w[tile_g.begin, tile_n, tile_k], gathered)
        y[tile_b.begin, tile_g.begin, tile_n, tile_p] = acc
    return y


def conv3d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, _, *in_dhw = x.shape
    out_c, _, *kernel = w.shape
    out_dhw = [
        (size + 2 * pad - dil * (k - 1) - 1) // st + 1
        for size, pad, dil, k, st in zip(in_dhw, PADDING, DILATION, kernel, STRIDE, strict=True)
    ]
    y = torch.empty(
        (batch, GROUPS, out_c // GROUPS, out_dhw[0] * out_dhw[1] * out_dhw[2]), device=x.device, dtype=x.dtype
    )
    shape = (out_dhw[1], out_dhw[2], kernel[1], kernel[2])
    conv3d_kernel(y, x, w.view(GROUPS, out_c // GROUPS, -1), *shape, *STRIDE, *PADDING, *DILATION)
    return y.view(batch, out_c, *out_dhw)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    x, w = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(conv3d)(x, w)))
