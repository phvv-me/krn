"""KernelBench level 1, problem 43 in Helion: 3D max pooling with a cubic kernel 3, stride 2, padding 1 and dilation 3.

The tiled form of Helion's examples/add.py (revision v1.6.0) laid over the output: hl.tile over the (batch, channel)
volumes, the output depths, 16 output rows and 64 contiguous output columns (the fastest of 1 to 16 rows on the RTX
5080), the window's three axes unrolled with hl.static_range, each an hl.load at the dilated input positions whose
padding taps are masked and replaced by -inf, so they never win; FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING, DILATION = 3, 2, 1, 3


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 16, 64], num_warps=2, _triton_config_enable_fp_fusion=False))
def max_pool3d_kernel(
    x: torch.Tensor,
    out_d: int,
    out_h: int,
    out_w: int,
    kernel: hl.constexpr,
    stride: hl.constexpr,
    padding: hl.constexpr,
    dilation: hl.constexpr,
) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    volumes, depth, height, width = x.size()
    out = torch.empty([volumes, out_d, out_h, out_w], dtype=x.dtype, device=x.device)
    for tile_v, tile_d, tile_h, tile_w in hl.tile([volumes, out_d, out_h, out_w]):
        best = hl.full([tile_v, tile_d, tile_h, tile_w], float("-inf"), dtype=torch.float32)
        for kd in hl.static_range(kernel):
            i = tile_d.index * stride - padding + kd * dilation
            for kh in hl.static_range(kernel):
                j = tile_h.index * stride - padding + kh * dilation
                for kw in hl.static_range(kernel):
                    k = tile_w.index * stride - padding + kw * dilation
                    valid = (
                        ((i >= 0) & (i < depth))[:, None, None]
                        & ((j >= 0) & (j < height))[None, :, None]
                        & ((k >= 0) & (k < width))[None, None, :]
                    )[None]
                    v = hl.load(x, [tile_v, i, j, k], extra_mask=valid)
                    best = torch.maximum(best, torch.where(valid, v, float("-inf")))
        out[tile_v, tile_d, tile_h, tile_w] = best
    return out


def max_pool3d(x: torch.Tensor) -> torch.Tensor:
    batch, channels, *sizes = x.shape
    out_d, out_h, out_w = ((size + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE + 1 for size in sizes)
    y = max_pool3d_kernel(x.view(-1, *sizes), out_d, out_h, out_w, KERNEL, STRIDE, PADDING, DILATION)
    return y.view(batch, channels, out_d, out_h, out_w)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(max_pool3d)(hold(x, "cuda"))))
