"""KernelBench level 1, problem 36 in Helion: RMS normalization over the channel axis of an NCHW tensor, at every
pixel x / sqrt(mean of x^2 over the channels + 1e-5).

The tile over the kept axes of L1_047's Helion sum over a middle axis, with the reduced axis loaded whole as in Helion's
examples/rms_norm.py (revision v1.6.0): the input viewed as (batch, channels, pixels), one hl.tile over batch and 128
contiguous pixels, each tile loading all its channels, so the values are read once and written once. FMA contraction
off; float32 throughout."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1, 128], num_warps=8, _triton_config_enable_fp_fusion=False))
def rms_norm_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    b, c, p = x.size()
    out = torch.empty_like(x)
    for tile_b, tile_p in hl.tile([b, p]):
        values = x[tile_b, :, tile_p]
        rms = torch.sqrt((values * values).sum(dim=1) / c + 1e-5)
        out[tile_b, :, tile_p] = values / rms[:, None, :]
    return out


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return rms_norm_kernel(x.view(x.shape[0], x.shape[1], -1)).view(x.shape)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(rms_norm)(hold(x, "cuda"))))
