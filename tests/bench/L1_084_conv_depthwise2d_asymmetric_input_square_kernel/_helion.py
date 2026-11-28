"""KernelBench level 1, problem 84 in Helion: a depthwise 2-D convolution, one 3 by 3 filter per channel, stride 1,
padding 0, dilation 1, no bias.

A direct stencil, not a GEMM: the tiled form of Helion's examples/add.py (revision bfa02d4f) laid over the output, an
hl.tile over batch, channel, 2 output rows and 512 output columns (a whole row here), the kernel's taps unrolled
with hl.static_range, each an hl.load at the shifted input positions (taps in the padding masked to zero) times the
channel's weight; FMA contraction off, float32 throughout."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, DILATION = 1, 0, 1


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 2, 512], num_warps=4, _triton_config_enable_fp_fusion=False))
def depthwise_conv2d_kernel(
    x: torch.Tensor,
    w: torch.Tensor,
    out_h: int,
    out_w: int,
    kernel_h: hl.constexpr,
    kernel_w: hl.constexpr,
    stride: hl.constexpr,
    padding: hl.constexpr,
    dilation: hl.constexpr,
) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    batch, channels, height, width = x.size()
    out = torch.empty([batch, channels, out_h, out_w], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_h, tile_w in hl.tile([batch, channels, out_h, out_w]):
        acc = hl.zeros([tile_n, tile_c, tile_h, tile_w], dtype=torch.float32)
        for u in hl.static_range(kernel_h):
            i = tile_h.index * stride - padding + u * dilation
            for v in hl.static_range(kernel_w):
                j = tile_w.index * stride - padding + v * dilation
                valid = ((i[:, None] >= 0) & (i[:, None] < height) & (j[None, :] >= 0) & (j[None, :] < width))[
                    None, None
                ]
                tap = torch.where(valid, hl.load(x, [tile_n, tile_c, i, j], extra_mask=valid), 0.0)
                acc = acc + tap * w[tile_c, 0, u, v][None, :, None, None]
        out[tile_n, tile_c, tile_h, tile_w] = acc
    return out


def depthwise_conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    kernel_h, kernel_w = w.shape[2:]
    out_h = (x.shape[2] + 2 * PADDING - DILATION * (kernel_h - 1) - 1) // STRIDE + 1
    out_w = (x.shape[3] + 2 * PADDING - DILATION * (kernel_w - 1) - 1) // STRIDE + 1
    return depthwise_conv2d_kernel(x, w, out_h, out_w, kernel_h, kernel_w, STRIDE, PADDING, DILATION)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    x, w = data.inputs
    data.check(to_numpy(bench(depthwise_conv2d)(hold(x, "cuda"), hold(w, "cuda"))))
