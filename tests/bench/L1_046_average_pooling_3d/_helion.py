"""KernelBench level 1, problem 46 in Helion: 3D average pooling with a cubic kernel 3, stride 2 and padding 1, the
padding counted as zeros (count_include_pad), so every window divides by 27.

The tiled form of Helion's examples/add.py (revision v1.6.0) laid over the output: hl.tile over the (batch, channel)
volumes, the output depths, 16 output rows and 128 contiguous output columns (the fastest of 1 to 16 rows on the RTX
5080), the window's three axes unrolled in order with hl.static_range into a float32 sum, each an hl.load whose
padding taps are masked to zero, then one division by the window; fast_math left off; FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING = 3, 2, 1


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 16, 128], num_warps=4, _triton_config_enable_fp_fusion=False))
def avg_pool3d_kernel(
    x: torch.Tensor,
    out_d: int,
    out_h: int,
    out_w: int,
    kernel: hl.constexpr,
    stride: hl.constexpr,
    padding: hl.constexpr,
) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    volumes, depth, height, width = x.size()
    out = torch.empty([volumes, out_d, out_h, out_w], dtype=x.dtype, device=x.device)
    for tile_v, tile_d, tile_h, tile_w in hl.tile([volumes, out_d, out_h, out_w]):
        total = hl.zeros([tile_v, tile_d, tile_h, tile_w], dtype=torch.float32)
        for kd in hl.static_range(kernel):
            i = tile_d.index * stride - padding + kd
            for kh in hl.static_range(kernel):
                j = tile_h.index * stride - padding + kh
                for kw in hl.static_range(kernel):
                    k = tile_w.index * stride - padding + kw
                    valid = (
                        ((i >= 0) & (i < depth))[:, None, None]
                        & ((j >= 0) & (j < height))[None, :, None]
                        & ((k >= 0) & (k < width))[None, None, :]
                    )[None]
                    total = total + hl.load(x, [tile_v, i, j, k], extra_mask=valid)
        out[tile_v, tile_d, tile_h, tile_w] = total / (kernel * kernel * kernel)
    return out


def avg_pool3d(x: torch.Tensor) -> torch.Tensor:
    batch, channels, *sizes = x.shape
    out_d, out_h, out_w = ((size + 2 * PADDING - KERNEL) // STRIDE + 1 for size in sizes)
    y = avg_pool3d_kernel(x.view(-1, *sizes), out_d, out_h, out_w, KERNEL, STRIDE, PADDING)
    return y.view(batch, channels, out_d, out_h, out_w)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(avg_pool3d)(hold(x, "cuda"))))
