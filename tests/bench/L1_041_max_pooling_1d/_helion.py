"""KernelBench level 1, problem 41 in Helion: 1D max pooling with kernel 8, stride 1, padding 4 and dilation 3.

The tiled form of Helion's examples/add.py (revision v1.6.0) laid over the output: hl.tile over the (batch, feature)
rows and 1024 contiguous output positions, the window's taps unrolled with hl.static_range, each an hl.load at the
dilated input positions whose padding taps are masked and replaced by -inf, so they never win; FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

KERNEL, STRIDE, PADDING, DILATION = 8, 1, 4, 3


@helion.kernel(config=helion.Config(block_sizes=[1, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def max_pool1d_kernel(
    x: torch.Tensor,
    out_length: int,
    kernel: hl.constexpr,
    stride: hl.constexpr,
    padding: hl.constexpr,
    dilation: hl.constexpr,
) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    rows, length = x.size()
    out = torch.empty([rows, out_length], dtype=x.dtype, device=x.device)
    for tile_r, tile_o in hl.tile([rows, out_length]):
        best = hl.full([tile_r, tile_o], float("-inf"), dtype=torch.float32)
        for k in hl.static_range(kernel):
            pos = tile_o.index * stride - padding + k * dilation
            valid = ((pos >= 0) & (pos < length))[None, :]
            best = torch.maximum(best, torch.where(valid, hl.load(x, [tile_r, pos], extra_mask=valid), float("-inf")))
        out[tile_r, tile_o] = best
    return out


def max_pool1d(x: torch.Tensor) -> torch.Tensor:
    batch, features, length = x.shape
    out_length = (length + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE + 1
    y = max_pool1d_kernel(x.view(-1, length), out_length, KERNEL, STRIDE, PADDING, DILATION)
    return y.view(batch, features, out_length)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(max_pool1d)(hold(x, "cuda"))))
