"""KernelBench level 1, problem 36 in Triton: RMS normalization over the channel axis of an NCHW tensor, at every
pixel x / sqrt(mean of x^2 over the channels + 1e-5).

The strided-axis tile of L1_047's Triton sum over a middle axis: each program owns one sample and a block of BLOCK
contiguous pixels, loads all its channels at once as a (channels, BLOCK) tile, so the loads coalesce along the pixels,
and holds the tile in registers, so each value is read once and written once. The channel count is padded to a power
of two and masked. int64 offsets; the sum of squares in float32; the square root and the division are correctly
rounded."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 128


@triton.jit
def rms_norm_kernel(y_ptr, x_ptr, channels, pixels, CHANNELS: tl.constexpr, BLOCK: tl.constexpr):
    sample = tl.program_id(0).to(tl.int64) * channels * pixels
    p = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    c = tl.arange(0, CHANNELS)
    offs = sample + c[:, None].to(tl.int64) * pixels + p[None, :]
    mask = (c[:, None] < channels) & (p[None, :] < pixels)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    mean = tl.div_rn(tl.sum(x * x, 0), channels.to(tl.float32))
    tl.store(y_ptr + offs, tl.div_rn(x, tl.sqrt_rn(mean + 1e-5)[None, :]), mask=mask)


@cache
def _launch(channels: int) -> tuple[int, int]:
    """The padded channel count and the warp count of a (channels, BLOCK) tile, worked out once per channel count."""
    padded = triton.next_power_of_2(channels)
    return padded, 8 if padded * BLOCK >= 8192 else 4


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    batch, channels = x.shape[:2]
    pixels = x[0, 0].numel()
    y = torch.empty_like(x)
    padded, warps = _launch(channels)
    rms_norm_kernel[(batch, triton.cdiv(pixels, BLOCK))](
        y, x, channels, pixels, CHANNELS=padded, BLOCK=BLOCK, num_warps=warps
    )
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(rms_norm)(hold(x, "cuda"))))
