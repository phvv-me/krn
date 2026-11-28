"""KernelBench level 1, problem 44 in Helion: 1D average pooling with kernel 8, stride 1 and padding 4, the padding
counted as zeros (count_include_pad), so every window divides by 8.

The tiled form of Helion's examples/add.py (revision v1.6.0) laid over the output: hl.tile over the (batch, channel)
rows and 1024 contiguous output positions, the window's taps unrolled in order with hl.static_range into a float32
sum, each an hl.load whose padding taps are masked to zero, then one division by the window; fast_math left off;
FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING = 8, 1, 4


@helion.kernel(config=helion.Config(block_sizes=[1, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def avg_pool1d_kernel(
    x: torch.Tensor, out_length: int, kernel: hl.constexpr, stride: hl.constexpr, padding: hl.constexpr
) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    rows, length = x.size()
    out = torch.empty([rows, out_length], dtype=x.dtype, device=x.device)
    for tile_r, tile_o in hl.tile([rows, out_length]):
        total = hl.zeros([tile_r, tile_o], dtype=torch.float32)
        for k in hl.static_range(kernel):
            pos = tile_o.index * stride - padding + k
            total = total + hl.load(x, [tile_r, pos], extra_mask=((pos >= 0) & (pos < length))[None, :])
        out[tile_r, tile_o] = total / kernel
    return out


def avg_pool1d(x: torch.Tensor) -> torch.Tensor:
    batch, channels, length = x.shape
    out_length = (length + 2 * PADDING - KERNEL) // STRIDE + 1
    return avg_pool1d_kernel(x.view(-1, length), out_length, KERNEL, STRIDE, PADDING).view(batch, channels, out_length)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(avg_pool1d)(hold(x, "cuda"))))
