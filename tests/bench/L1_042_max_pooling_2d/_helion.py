"""KernelBench level 1, problem 42 in Helion: 2D max pooling with a square kernel 4, stride 1, padding 1 and dilation 1.

The tiled form of Helion's examples/add.py (revision v1.6.0) laid over the output: hl.tile over the (batch, channel)
planes, the output rows and 512 contiguous output columns, the window's rows and columns unrolled with
hl.static_range, each an hl.load at the dilated input positions whose padding taps are masked and replaced by -inf,
so they never win; FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING, DILATION = 4, 1, 1, 1


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 512], num_warps=4, _triton_config_enable_fp_fusion=False))
def max_pool2d_kernel(
    x: torch.Tensor,
    out_h: int,
    out_w: int,
    kernel: hl.constexpr,
    stride: hl.constexpr,
    padding: hl.constexpr,
    dilation: hl.constexpr,
) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    planes, height, width = x.size()
    out = torch.empty([planes, out_h, out_w], dtype=x.dtype, device=x.device)
    for tile_p, tile_h, tile_w in hl.tile([planes, out_h, out_w]):
        best = hl.full([tile_p, tile_h, tile_w], float("-inf"), dtype=torch.float32)
        for kh in hl.static_range(kernel):
            i = tile_h.index * stride - padding + kh * dilation
            for kw in hl.static_range(kernel):
                j = tile_w.index * stride - padding + kw * dilation
                valid = ((i[:, None] >= 0) & (i[:, None] < height) & (j[None, :] >= 0) & (j[None, :] < width))[None]
                v = hl.load(x, [tile_p, i, j], extra_mask=valid)
                best = torch.maximum(best, torch.where(valid, v, float("-inf")))
        out[tile_p, tile_h, tile_w] = best
    return out


def max_pool2d(x: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    out_h, out_w = ((size + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE + 1 for size in (height, width))
    y = max_pool2d_kernel(x.view(-1, height, width), out_h, out_w, KERNEL, STRIDE, PADDING, DILATION)
    return y.view(batch, channels, out_h, out_w)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(max_pool2d)(hold(x, "cuda"))))
