"""KernelBench level 1, problem 35 in Triton: group normalization into 8 groups, eps 1e-5, unit scale and zero shift.

Each (sample, group) is one contiguous row of features / 8 x dim1 x dim2 values with its own statistic (224 rows of
2097152 at kb), too long for one program, so each row is cut into chunks: the split path of this suite's L1_040
_triton.py, after the Triton layer-norm tutorial (python/tutorials/05-layer-norm.py, revision v3.9.0). The first
kernel sums each chunk's values and squares, both shifted by the row's first value so the variance keeps its digits;
the second joins a row's chunk sums into its mean and scale and normalizes its own chunk, walking the programs
backwards so its first reads hit the L2 lines the first kernel read last. Two reads and one write; float32 statistics;
int64 offsets."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 4096
CHUNKS = 256
GROUPS = 8


@triton.jit
def chunk_stats_kernel(
    parts_ptr, x_ptr, n_cols, CHUNK: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr, EVEN: tl.constexpr
):
    row = tl.program_id(0) // CHUNKS
    part = tl.program_id(0) % CHUNKS
    row_ptr = x_ptr + row.to(tl.int64) * n_cols
    shift = tl.load(row_ptr)
    lo = part * CHUNK
    hi = tl.minimum(lo + CHUNK, n_cols)
    cols = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], tl.float32)
    squares = tl.zeros([BLOCK], tl.float32)
    for start in range(lo, hi, BLOCK):
        offs = start + cols
        d = (tl.load(row_ptr + offs) if EVEN else tl.load(row_ptr + offs, mask=offs < hi, other=shift)) - shift
        total += d
        squares += d * d
    stats = parts_ptr + row * 2 * CHUNKS + part
    tl.store(stats, tl.sum(total, 0))
    tl.store(stats + CHUNKS, tl.sum(squares, 0))


@triton.jit
def normalize_kernel(
    y_ptr, x_ptr, parts_ptr, n_cols, CHUNK: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr, EVEN: tl.constexpr
):
    pid = tl.num_programs(0) - 1 - tl.program_id(0)
    row = pid // CHUNKS
    part = pid % CHUNKS
    offset = row.to(tl.int64) * n_cols
    stats = parts_ptr + row * 2 * CHUNKS + tl.arange(0, CHUNKS)
    shifted = tl.sum(tl.load(stats), 0) / n_cols
    rstd = 1 / tl.sqrt_rn(tl.sum(tl.load(stats + CHUNKS), 0) / n_cols - shifted * shifted + 1e-5)
    mean = tl.load(x_ptr + offset) + shifted
    lo = part * CHUNK
    hi = tl.minimum(lo + CHUNK, n_cols)
    cols = tl.arange(0, BLOCK)
    for start in range(lo, hi, BLOCK):
        offs = offset + start + cols
        if EVEN:
            tl.store(y_ptr + offs, (tl.load(x_ptr + offs) - mean) * rstd)
        else:
            mask = start + cols < hi
            tl.store(y_ptr + offs, (tl.load(x_ptr + offs, mask=mask) - mean) * rstd, mask=mask)


@cache
def _launch(cols: int) -> dict[str, int]:
    """The chunking of a row of `cols` values, worked out once per row length: up to CHUNKS chunks, each a whole number
    of blocks, the block no longer than the row."""
    block = min(BLOCK, triton.next_power_of_2(cols))
    chunks = min(CHUNKS, triton.next_power_of_2(triton.cdiv(cols, block)))
    chunk = triton.cdiv(cols, chunks * block) * block
    return {"CHUNK": chunk, "CHUNKS": chunks, "BLOCK": block, "EVEN": cols % chunk == 0, "num_warps": 8}


def group_norm(x: torch.Tensor) -> torch.Tensor:
    rows = x.shape[0] * GROUPS
    cols = x.numel() // rows
    launch = _launch(cols)
    y = torch.empty_like(x)
    parts = torch.empty((rows, 2, launch["CHUNKS"]), dtype=torch.float32, device=x.device)
    chunk_stats_kernel[(rows * launch["CHUNKS"],)](parts, x, cols, **launch)
    normalize_kernel[(rows * launch["CHUNKS"],)](y, x, parts, cols, **launch)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(group_norm)(hold(x, "cuda"))))
