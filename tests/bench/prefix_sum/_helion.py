"""Cumulative sum along each row of a float32 batch with Helion: rows in tiles of 4, columns in 1024-column tiles, each
tile's prefix from torch.cumsum (lowered to hl.cumsum) plus the running carry of the tiles before it. At bfloat16 and
float8_e4m3fn the input loads narrow and sums in float32 registers, and the sums store as bfloat16 at bfloat16 and as
float32 otherwise.

GPU MODE problem 2, one long vector: one row holds too few programs for that scan, so the vector is viewed as rows of
chunks (as long as the largest power of two up to 4096 that divides its length) and scanned by reduce-then-scan (Merrill
and Garland, NVIDIA NVR-2016-002, without the look-back) in three kernels: one sums each chunk, one program scans the
chunk sums once, and the third starts each chunk from the inclusive sum of the chunks before it (a load masked off for
the first chunk). Fixed Configs, FMA contraction off."""

from functools import cache
from math import gcd

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from triton.compiler.errors import CompilationError

CHUNK = 4096


@helion.kernel(config=helion.Config(block_sizes=[4, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x, dtype=torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n].to(torch.float32)
            out[tile_m, tile_n] = (torch.cumsum(values, dim=1) + carry[:, None]).to(out.dtype)
            carry = carry + values.sum(dim=1)
    return out


@helion.kernel(config=helion.Config(block_sizes=[8, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def chunk_sums(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            total = total + x[tile_m, tile_n].sum(dim=1)
        out[tile_m] = total
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def row_scan(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            out[tile_m, tile_n] = torch.cumsum(values, dim=1) + carry[:, None]
            carry = carry + values.sum(dim=1)
    return out


@helion.kernel(config=helion.Config(block_sizes=[4, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def chunk_scan(x: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        before = tile_m.index - 1
        carry = hl.load(prefix, [before], extra_mask=(before >= 0) & (before < m))
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            out[tile_m, tile_n] = torch.cumsum(values, dim=1) + carry[:, None]
            carry = carry + values.sum(dim=1)
    return out


@cache
def _chunk(n: int) -> int:
    """The chunk length of a vector of `n`, worked out once per length so a call pays a lookup, not the arithmetic."""
    return gcd(n, CHUNK)


def prefix_sum(x: torch.Tensor) -> torch.Tensor:
    chunks = x.view(-1, _chunk(x.numel()))
    return chunk_scan(chunks, row_scan(chunk_sums(chunks).view(1, -1)).view(-1)).view(-1)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(prefix_sum if x.ndim == 1 else cumsum_rows)(hold(x, "cuda"))
    data.check(to_numpy(y))
