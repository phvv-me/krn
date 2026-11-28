"""KernelBench level 1, problem 37 in Triton: x divided by its Frobenius norm, the square root of the sum of every
element squared.

One statistic over the whole tensor, the extreme of few long statistics: the flattened tensor is cut into up to CHUNKS
chunks, a whole number of 4096-element blocks each, as this suite's GM_05 _triton.py cuts its vector (the flat block
grid of the Triton vector-add tutorial, python/tutorials/01-vector-add.py, revision v3.9.0, with a reduction body).
The first kernel writes each chunk's float32 sum of squares to a buffer of partials; the second joins the partials into
the norm in every program, the same tree in each, and divides its own chunk by it, walking the programs backwards so its
first reads hit the L2 lines the first kernel read last. No atomics, so the order is fixed; two reads and one write;
the square root and the division correctly rounded; int64 offsets."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 4096
CHUNKS = 1024


@triton.jit
def chunk_squares_kernel(parts_ptr, x_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    part = tl.program_id(0)
    lo = part.to(tl.int64) * CHUNK
    hi = tl.minimum(lo + CHUNK, n)
    cols = tl.arange(0, BLOCK)
    squares = tl.zeros([BLOCK], tl.float32)
    for start in range(lo, hi, BLOCK):
        offs = start + cols
        v = tl.load(x_ptr + offs) if EVEN else tl.load(x_ptr + offs, mask=offs < hi, other=0.0)
        squares += v * v
    tl.store(parts_ptr + part, tl.sum(squares, 0))


@triton.jit
def scale_kernel(
    y_ptr, x_ptr, parts_ptr, n, CHUNK: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr, EVEN: tl.constexpr
):
    part = tl.num_programs(0) - 1 - tl.program_id(0)
    norm = tl.sqrt_rn(tl.sum(tl.load(parts_ptr + tl.arange(0, CHUNKS)), 0))
    lo = part.to(tl.int64) * CHUNK
    hi = tl.minimum(lo + CHUNK, n)
    cols = tl.arange(0, BLOCK)
    for start in range(lo, hi, BLOCK):
        offs = start + cols
        if EVEN:
            tl.store(y_ptr + offs, tl.div_rn(tl.load(x_ptr + offs), norm))
        else:
            mask = offs < hi
            tl.store(y_ptr + offs, tl.div_rn(tl.load(x_ptr + offs, mask=mask), norm), mask=mask)


@cache
def _launch(n: int) -> tuple[int, dict[str, int]]:
    """The chunk count of `n` values and the kernels' launch, worked out once per size: up to CHUNKS chunks, each a
    whole number of blocks, the block no longer than the tensor."""
    block = min(BLOCK, triton.next_power_of_2(n))
    chunks = min(CHUNKS, triton.next_power_of_2(triton.cdiv(n, block)))
    chunk = triton.cdiv(n, chunks * block) * block
    return chunks, {"CHUNK": chunk, "BLOCK": block, "EVEN": n % chunk == 0, "num_warps": 8}


def frobenius_normalize(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    chunks, launch = _launch(n)
    y = torch.empty_like(x)
    parts = torch.empty(chunks, dtype=torch.float32, device=x.device)
    chunk_squares_kernel[(chunks,)](parts, x, n, **launch)
    scale_kernel[(chunks,)](y, x, parts, n, CHUNKS=chunks, **launch)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(frobenius_normalize)(hold(x, "cuda"))))
