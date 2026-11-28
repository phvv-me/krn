"""KernelBench level 1, problem 33 in Triton: batch normalization with training statistics, eps 1e-5, unit scale and
zero shift, the biased variance.

Each channel's statistic runs over the batch and the plane of an NCHW tensor (64 statistics of 16777216 values at kb):
few long statistics along a strided axis. Each (sample, channel) plane is a contiguous row, loaded along it and
accumulated across the batch as L1_047's middle-axis sum does, and each row is cut into chunks: the split path of this
suite's L1_040 _triton.py, after the Triton layer-norm tutorial (python/tutorials/05-layer-norm.py, revision v3.9.0).
The first kernel sums each chunk's values and squares, both shifted by the channel's first value so the variance keeps
its digits; the second joins a channel's chunk sums over every sample into its mean and scale and normalizes its own
chunk, walking the programs backwards so its first reads hit the L2 lines the first kernel read last. The chunk count is
chosen so a channel has at most PARTS chunk sums to join. Two reads and one write; float32 statistics; int64 offsets."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 4096
PARTS = 256


@triton.jit
def chunk_stats_kernel(
    parts_ptr,
    x_ptr,
    channels,
    plane,
    CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    PARTS: tl.constexpr,
):
    row = tl.program_id(0) // CHUNKS
    part = tl.program_id(0) % CHUNKS
    sample = row // channels
    channel = row % channels
    row_ptr = x_ptr + row.to(tl.int64) * plane
    shift = tl.load(x_ptr + channel.to(tl.int64) * plane)
    lo = part * CHUNK
    hi = tl.minimum(lo + CHUNK, plane)
    cols = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], tl.float32)
    squares = tl.zeros([BLOCK], tl.float32)
    for start in range(lo, hi, BLOCK):
        offs = start + cols
        d = (tl.load(row_ptr + offs) if EVEN else tl.load(row_ptr + offs, mask=offs < hi, other=shift)) - shift
        total += d
        squares += d * d
    stats = parts_ptr + channel * 2 * PARTS + sample * CHUNKS + part
    tl.store(stats, tl.sum(total, 0))
    tl.store(stats + PARTS, tl.sum(squares, 0))


@triton.jit
def normalize_kernel(
    y_ptr,
    x_ptr,
    parts_ptr,
    channels,
    plane,
    batch,
    count,
    CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    PARTS: tl.constexpr,
):
    pid = tl.num_programs(0) - 1 - tl.program_id(0)
    row = pid // CHUNKS
    part = pid % CHUNKS
    channel = row % channels
    offset = row.to(tl.int64) * plane
    sums = tl.arange(0, PARTS)
    stats = parts_ptr + channel * 2 * PARTS + sums
    filled = sums < batch * CHUNKS
    shifted = tl.sum(tl.load(stats, mask=filled, other=0.0), 0) / count
    rstd = 1 / tl.sqrt_rn(tl.sum(tl.load(stats + PARTS, mask=filled, other=0.0), 0) / count - shifted * shifted + 1e-5)
    mean = tl.load(x_ptr + channel.to(tl.int64) * plane) + shifted
    lo = part * CHUNK
    hi = tl.minimum(lo + CHUNK, plane)
    cols = tl.arange(0, BLOCK)
    for start in range(lo, hi, BLOCK):
        offs = offset + start + cols
        if EVEN:
            tl.store(y_ptr + offs, (tl.load(x_ptr + offs) - mean) * rstd)
        else:
            mask = start + cols < hi
            tl.store(y_ptr + offs, (tl.load(x_ptr + offs, mask=mask) - mean) * rstd, mask=mask)


@cache
def _launch(batch: int, plane: int) -> dict[str, int]:
    """The chunking of `batch` planes of `plane` values per channel, worked out once per shape: as many chunks per
    plane as keep a channel's chunk sums within PARTS, each chunk a whole number of blocks, the block no longer than
    the plane; the sums of a channel are laid out PARTS apart."""
    block = min(BLOCK, triton.next_power_of_2(plane))
    chunks = max(1, min(PARTS // triton.next_power_of_2(batch), triton.next_power_of_2(triton.cdiv(plane, block))))
    chunk = triton.cdiv(plane, chunks * block) * block
    return {"CHUNK": chunk, "CHUNKS": chunks, "BLOCK": block, "EVEN": plane % chunk == 0, "PARTS": PARTS}


def batch_norm(x: torch.Tensor) -> torch.Tensor:
    batch, channels = x.shape[:2]
    plane = x.numel() // (batch * channels)
    launch = _launch(batch, plane)
    y = torch.empty_like(x)
    parts = torch.empty((channels, 2, PARTS), dtype=torch.float32, device=x.device)
    grid = (batch * channels * launch["CHUNKS"],)
    chunk_stats_kernel[grid](parts, x, channels, plane, num_warps=8, **launch)
    normalize_kernel[grid](y, x, parts, channels, plane, batch, batch * plane, num_warps=8, **launch)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(batch_norm)(hold(x, "cuda"))))
