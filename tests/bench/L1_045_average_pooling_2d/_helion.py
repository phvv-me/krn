"""KernelBench level 1, problem 45 in Helion: 2D average pooling with a square kernel 11, stride 11 and no padding.

The tiled form of Helion's examples/add.py (revision v1.6.0) laid over the output: hl.tile over the (batch, channel)
planes, the output rows and 256 contiguous output columns, the window's rows and columns unrolled in order with
hl.static_range into a float32 sum, each an hl.load whose out-of-range taps are masked to zero, then one division by
the window (count_include_pad, so always 121); fast_math left off; FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING = 11, 11, 0


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 256], num_warps=4, _triton_config_enable_fp_fusion=False))
def avg_pool2d_kernel(
    x: torch.Tensor, out_h: int, out_w: int, kernel: hl.constexpr, stride: hl.constexpr, padding: hl.constexpr
) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    planes, height, width = x.size()
    out = torch.empty([planes, out_h, out_w], dtype=x.dtype, device=x.device)
    for tile_p, tile_h, tile_w in hl.tile([planes, out_h, out_w]):
        total = hl.zeros([tile_p, tile_h, tile_w], dtype=torch.float32)
        for kh in hl.static_range(kernel):
            i = tile_h.index * stride - padding + kh
            for kw in hl.static_range(kernel):
                j = tile_w.index * stride - padding + kw
                valid = ((i[:, None] >= 0) & (i[:, None] < height) & (j[None, :] >= 0) & (j[None, :] < width))[None]
                total = total + hl.load(x, [tile_p, i, j], extra_mask=valid)
        out[tile_p, tile_h, tile_w] = total / (kernel * kernel)
    return out


def avg_pool2d(x: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    out_h, out_w = ((size + 2 * PADDING - KERNEL) // STRIDE + 1 for size in (height, width))
    y = avg_pool2d_kernel(x.view(-1, height, width), out_h, out_w, KERNEL, STRIDE, PADDING)
    return y.view(batch, channels, out_h, out_w)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(avg_pool2d)(hold(x, "cuda"))))
