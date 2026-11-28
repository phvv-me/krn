"""KernelBench level 1, problem 86 in Helion: a depthwise-separable 2-D convolution, a depthwise 3 by 3 stage with
stride 1 and padding 1, then a pointwise 1 by 1 stage to the output channels, no bias; two kernels.

The depthwise stage is a direct stencil in the tiled form of Helion's examples/add.py (revision bfa02d4f): an hl.tile
over batch, channel, 2 rows and 512 columns, the taps unrolled with hl.static_range, each an hl.load at the shifted
positions with the padding taps masked to zero, times the channel's weight. The pointwise stage is examples/matmul.py
(same revision) with the sample as a third tile axis: torch.addmm of the weight tile and the depthwise output's tile,
fixed 128 by 128 by 32 tiles. The dots are IEEE float32 (dot_precision "ieee"), FMA contraction off in both."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

PADDING = 1


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 2, 512], num_warps=4, _triton_config_enable_fp_fusion=False))
def depthwise_kernel(x: torch.Tensor, w: torch.Tensor, kernel: hl.constexpr, padding: hl.constexpr) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    batch, channels, height, width = x.size()
    out = torch.empty_like(x)
    for tile_n, tile_c, tile_h, tile_w in hl.tile([batch, channels, height, width]):
        acc = hl.zeros([tile_n, tile_c, tile_h, tile_w], dtype=torch.float32)
        for u in hl.static_range(kernel):
            i = tile_h.index - padding + u
            for v in hl.static_range(kernel):
                j = tile_w.index - padding + v
                valid = ((i[:, None] >= 0) & (i[:, None] < height) & (j[None, :] >= 0) & (j[None, :] < width))[
                    None, None
                ]
                tap = torch.where(valid, hl.load(x, [tile_n, tile_c, i, j], extra_mask=valid), 0.0)
                acc = acc + tap * w[tile_c, 0, u, v][None, :, None, None]
        out[tile_n, tile_c, tile_h, tile_w] = acc
    return out


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    config=helion.Config(
        block_sizes=[1, 128, 128, 32], num_warps=8, num_stages=2, _triton_config_enable_fp_fusion=False
    ),
)
def pointwise_kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    batch, in_c, pixels = x.size()
    out_c = w.size(0)
    out = torch.empty([batch, out_c, pixels], dtype=torch.float32, device=x.device)
    for tile_n, tile_o, tile_p in hl.tile([batch, out_c, pixels]):
        acc = hl.zeros([tile_o, tile_p], dtype=torch.float32)
        for tile_c in hl.tile(in_c):
            acc = torch.addmm(acc, w[tile_o, tile_c], x[tile_n.begin, tile_c, tile_p])
        out[tile_n.begin, tile_o, tile_p] = acc
    return out


def depthwise_separable(x: torch.Tensor, depthwise: torch.Tensor, pointwise: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    mid = depthwise_kernel(x, depthwise, depthwise.shape[2], PADDING)
    out = pointwise_kernel(mid.view(batch, channels, height * width), pointwise.view(pointwise.shape[0], channels))
    return out.view(batch, -1, height, width)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    x, depthwise, pointwise = (hold(v, "cuda") for v in data.inputs)
    data.check(to_numpy(bench(depthwise_separable)(x, depthwise, pointwise)))
