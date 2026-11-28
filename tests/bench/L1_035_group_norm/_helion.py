"""KernelBench level 1, problem 35 in Helion: group normalization into 8 groups, eps 1e-5, unit scale and zero shift.

Each (sample, group) is one contiguous row of features / 8 x dim1 x dim2 values with its own statistic, cut into chunks
as this suite's L1_040 _helion.py cuts a long row, after Helion's examples/layer_norm.py (revision v1.6.0): the rows
are viewed as (rows, chunks, chunk) with the chunk count the largest power of two up to 256 that divides a row, the
first kernel sums each chunk's values and squares on a (rows, chunks) grid, both shifted by the row's first value so the
variance keeps its digits, and the second joins a row's chunk sums into its mean and scale and normalizes its chunk.
Two reads and one write; float32 statistics; FMA contraction off."""

from functools import cache

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

CHUNKS = 256
CHUNK_MIN = 4096
GROUPS = 8


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 4096], num_warps=8, _triton_config_enable_fp_fusion=False))
def chunk_stats_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, c, k = x.size()
    parts = torch.empty([2, m, c], dtype=torch.float32, device=x.device)
    for tile_m, tile_c in hl.tile([m, c]):
        shift = x[tile_m, 0, 0]
        total = hl.zeros([tile_m, tile_c], dtype=torch.float32)
        squares = hl.zeros([tile_m, tile_c], dtype=torch.float32)
        for tile_k in hl.tile(k):
            d = x[tile_m, tile_c, tile_k] - shift[:, None, None]
            total = total + d.sum(dim=2)
            squares = squares + (d * d).sum(dim=2)
        parts[0, tile_m, tile_c] = total
        parts[1, tile_m, tile_c] = squares
    return parts


@helion.kernel(config=helion.Config(block_sizes=[1, 1, 4096], num_warps=8, _triton_config_enable_fp_fusion=False))
def normalize_kernel(x: torch.Tensor, parts: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, c, k = x.size()
    out = torch.empty_like(x)
    for tile_m, tile_c in hl.tile([m, c]):
        shifted = parts[0, tile_m, :].sum(dim=1) / (c * k)
        rstd = torch.rsqrt(parts[1, tile_m, :].sum(dim=1) / (c * k) - shifted * shifted + 1e-5)
        mean = x[tile_m, 0, 0] + shifted
        for tile_k in hl.tile(k):
            out[tile_m, tile_c, tile_k] = (x[tile_m, tile_c, tile_k] - mean[:, None, None]) * rstd[:, None, None]
    return out


@cache
def _chunks(cols: int) -> int:
    """The largest power of two up to CHUNKS that divides a row of `cols` into chunks of CHUNK_MIN values or more,
    worked out once per row length."""
    chunks = CHUNKS
    while chunks > 1 and (cols % chunks or cols // chunks < CHUNK_MIN):
        chunks //= 2
    return chunks


def group_norm(x: torch.Tensor) -> torch.Tensor:
    rows = x.shape[0] * GROUPS
    cols = x.numel() // rows
    chunked = x.view(rows, _chunks(cols), -1)
    return normalize_kernel(chunked, chunk_stats_kernel(chunked)).view(x.shape)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(group_norm)(hold(x, "cuda"))))
