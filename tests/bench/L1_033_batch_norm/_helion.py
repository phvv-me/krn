"""KernelBench level 1, problem 33 in Helion: batch normalization with training statistics, eps 1e-5, unit scale and
zero shift, the biased variance.

Each channel's statistic runs over the batch and the plane of an NCHW tensor, so each (sample, channel) plane is cut
into chunks as this suite's L1_040 _helion.py cuts a long row, after Helion's examples/layer_norm.py (revision
v1.6.0): the input is viewed as (batch, channels, chunks, chunk) with the chunk count the largest power of two that
divides a plane and keeps a channel's chunk sums within PARTS, the first kernel sums each chunk's values and squares on
a (batch, channels, chunks) grid, both shifted by the channel's first value so the variance keeps its digits, and the
second joins a channel's chunk sums over every sample into its mean and scale and normalizes its chunk. Loads run along
the contiguous plane and accumulate across the batch. Two reads and one write; float32 statistics; FMA contraction
off."""

from functools import cache

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

PARTS = 256
CHUNK_MIN = 4096


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 1, 4096], num_warps=8, _triton_config_enable_fp_fusion=False))
def chunk_stats_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    b, c, h, k = x.size()
    parts = torch.empty([2, b, c, h], dtype=torch.float32, device=x.device)
    for tile_b, tile_c, tile_h in hl.tile([b, c, h]):
        shift = x[0, tile_c, 0, 0]
        total = hl.zeros([tile_b, tile_c, tile_h], dtype=torch.float32)
        squares = hl.zeros([tile_b, tile_c, tile_h], dtype=torch.float32)
        for tile_k in hl.tile(k):
            d = x[tile_b, tile_c, tile_h, tile_k] - shift[None, :, None, None]
            total = total + d.sum(dim=3)
            squares = squares + (d * d).sum(dim=3)
        parts[0, tile_b, tile_c, tile_h] = total
        parts[1, tile_b, tile_c, tile_h] = squares
    return parts


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 1, 4096], num_warps=8, _triton_config_enable_fp_fusion=False))
def normalize_kernel(x: torch.Tensor, parts: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    b, c, h, k = x.size()
    out = torch.empty_like(x)
    for tile_b, tile_c, tile_h in hl.tile([b, c, h]):
        shifted = parts[0, :, tile_c, :].sum(dim=2).sum(dim=0) / (b * h * k)
        rstd = torch.rsqrt(parts[1, :, tile_c, :].sum(dim=2).sum(dim=0) / (b * h * k) - shifted * shifted + 1e-5)
        mean = x[0, tile_c, 0, 0] + shifted
        for tile_k in hl.tile(k):
            normalized = (x[tile_b, tile_c, tile_h, tile_k] - mean[None, :, None, None]) * rstd[None, :, None, None]
            out[tile_b, tile_c, tile_h, tile_k] = normalized
    return out


@cache
def _chunks(batch: int, plane: int) -> int:
    """The largest power of two that divides a plane of `plane` values into chunks of CHUNK_MIN values or more and
    keeps a channel's `batch` times as many chunk sums within PARTS, worked out once per shape."""
    chunks = 1 << max(0, (PARTS // batch).bit_length() - 1)
    while chunks > 1 and (plane % chunks or plane // chunks < CHUNK_MIN):
        chunks //= 2
    return chunks


def batch_norm(x: torch.Tensor) -> torch.Tensor:
    batch, channels = x.shape[:2]
    plane = x.numel() // (batch * channels)
    chunked = x.view(batch, channels, _chunks(batch, plane), -1)
    return normalize_kernel(chunked, chunk_stats_kernel(chunked)).view(x.shape)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(batch_norm)(hold(x, "cuda"))))
