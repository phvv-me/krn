"""Shared by 6 helion versions of the leaderboard."""

import helion
import helion.language as hl
import torch
from helion.autotuner.config_fragment import BooleanFragment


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
