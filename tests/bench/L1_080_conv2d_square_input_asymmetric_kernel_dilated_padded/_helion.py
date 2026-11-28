"""KernelBench level 1, problem 80 in Helion: 2D convolution, kernel 5 x 9, stride 1, padding (2, 4), dilation (2, 3).

Implicit GEMM after Inductor's convolution2d template (torch/_inductor/kernel/conv.py, torch 2.15.0+cu132) in the tile
form of Helion's examples/matmul.py (revision bfa02d4f): hl.tile over the images, the groups, the output channels and
the output positions, each tile of channels times positions a GEMM whose K is the flat (input channel, kernel row,
kernel column) index, the weights' own row layout. Each A tile is an hl.load gathered from the flat input at the
strided, padded and dilated positions, out-of-image taps masked to zero, never an im2col buffer, and torch.addmm takes
it with the weights' tile at IEEE precision, channels by positions so the gathers and the stores run along contiguous
columns. A fixed Config of 64 channels by 256 positions by 8 of K (at small, with 4 output channels, most of a
tile is masked; those rows are launch-bound), 4 warps, 3 stages; FMA contraction off; Helion picks
int64 indices where the output passes 2**31 entries."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, DILATION, GROUPS = (1, 1), (2, 4), (2, 3), 1


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    config=helion.Config(block_sizes=[64, 256, 8], num_warps=4, num_stages=3, _triton_config_enable_fp_fusion=False),
)
def conv2d_kernel(
    y: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    out_w: hl.constexpr,
    kernel_w: hl.constexpr,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
    padding_h: hl.constexpr,
    padding_w: hl.constexpr,
    dilation_h: hl.constexpr,
    dilation_w: hl.constexpr,
) -> torch.Tensor:
    """y: output (batch, groups, group_out_c, out_h * out_w); x: contiguous input; w: weights (groups,
    group_out_c, K)."""
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    batch, groups, group_out_c, positions = y.size()
    _, in_c, in_h, in_w = x.size()
    k_total = w.size(2)
    taps = k_total // (in_c // groups)
    flat = x.view(-1)
    for tile_b, tile_g, tile_n, tile_p in hl.tile(
        [batch, groups, group_out_c, positions], block_size=[1, 1, None, None]
    ):
        top = tile_p.index // out_w * stride_h - padding_h
        left = tile_p.index % out_w * stride_w - padding_w
        base = (tile_b.begin * in_c + tile_g.begin * (in_c // groups)) * (in_h * in_w)
        base = base + top * in_w + left
        acc = hl.zeros([tile_n, tile_p], dtype=torch.float32)
        for tile_k in hl.tile(k_total):
            tap = tile_k.index % taps
            u = tap // kernel_w * dilation_h
            v = tap % kernel_w * dilation_w
            i = u[:, None] + top[None, :]
            j = v[:, None] + left[None, :]
            inside = (i >= 0) & (i < in_h) & (j >= 0) & (j < in_w) & (tile_k.index < k_total)[:, None]
            offset = (tile_k.index // taps * in_h + u) * in_w + v
            gathered = hl.load(flat, [offset[:, None] + base[None, :]], extra_mask=inside)
            acc = torch.addmm(acc, w[tile_g.begin, tile_n, tile_k], gathered)
        y[tile_b.begin, tile_g.begin, tile_n, tile_p] = acc
    return y


def conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, _, *in_hw = x.shape
    out_c, _, *kernel = w.shape
    out_hw = [
        (size + 2 * pad - dil * (k - 1) - 1) // st + 1
        for size, pad, dil, k, st in zip(in_hw, PADDING, DILATION, kernel, STRIDE, strict=True)
    ]
    y = torch.empty((batch, GROUPS, out_c // GROUPS, out_hw[0] * out_hw[1]), device=x.device, dtype=x.dtype)
    conv2d_kernel(y, x, w.view(GROUPS, out_c // GROUPS, -1), out_hw[1], kernel[1], *STRIDE, *PADDING, *DILATION)
    return y.view(batch, out_c, *out_hw)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    x, w = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(conv2d)(x, w)))
