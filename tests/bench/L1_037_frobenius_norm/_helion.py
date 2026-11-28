"""KernelBench level 1, problem 37 in Helion: x divided by its Frobenius norm, the square root of the sum of every
element squared.

One statistic over the whole tensor, split as this suite's L1_040 _helion.py splits a long row, after Helion's
examples/layer_norm.py and examples/sum.py (revision v1.6.0): the flattened tensor is viewed as (chunks, chunk) with
the chunk count the largest power of two up to CHUNKS that divides it, the first kernel writes each chunk's float32 sum
of squares, and the second joins the partials into the norm in every program, the same tree in each, and divides its
chunk by it. No atomics, so the order is fixed; two reads and one write; FMA contraction off."""

from functools import cache

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

CHUNKS = 1024
CHUNK_MIN = 4096


@helion.kernel(config=helion.Config(block_sizes=[1, 4096], num_warps=8, _triton_config_enable_fp_fusion=False))
def chunk_squares_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    c, k = x.size()
    parts = torch.empty([c], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(c):
        squares = hl.zeros([tile_c], dtype=torch.float32)
        for tile_k in hl.tile(k):
            v = x[tile_c, tile_k]
            squares = squares + (v * v).sum(dim=1)
        parts[tile_c] = squares
    return parts


@helion.kernel(config=helion.Config(block_sizes=[1, 4096], num_warps=8, _triton_config_enable_fp_fusion=False))
def scale_kernel(x: torch.Tensor, parts: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    c, k = x.size()
    out = torch.empty_like(x)
    for tile_c in hl.tile(c):
        norm = torch.sqrt(parts[:].sum())
        for tile_k in hl.tile(k):
            out[tile_c, tile_k] = x[tile_c, tile_k] / norm
    return out


@cache
def _chunks(n: int) -> int:
    """The largest power of two up to CHUNKS that divides `n` values into chunks of CHUNK_MIN values or more, worked out
    once per size."""
    chunks = CHUNKS
    while chunks > 1 and (n % chunks or n // chunks < CHUNK_MIN):
        chunks //= 2
    return chunks


def frobenius_normalize(x: torch.Tensor) -> torch.Tensor:
    chunked = x.view(_chunks(x.numel()), -1)
    return scale_kernel(chunked, chunk_squares_kernel(chunked)).view(x.shape)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(frobenius_normalize)(hold(x, "cuda"))))
