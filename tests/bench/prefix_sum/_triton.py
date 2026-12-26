"""KernelBench level 1, problem 89 in Triton: the cumulative sum along each row, one program per row. The row is scanned
in blocks of up to 1024 elements with tl.cumsum, the block sized to the row as the fused softmax tutorial
(python/tutorials/02-fused-softmax.py) sizes it, and the block total is carried into the next block: the blocked loop of
the fused softmax, with the running state a sum. The sums return bfloat16 at bf16 and float32 for float32 and fp8
inputs.

GPU MODE problem 2, one long vector: one row holds too few programs for that scan, so the vector is cut into
4096-element chunks and scanned by reduce-then-scan (Merrill and Garland, NVIDIA NVR-2016-002, without the look-back)
with the same blocked loop: one program a chunk sums it, one program scans the chunk sums, and one program a chunk scans
it from the inclusive sum of the chunks before it; int64 offsets, float32 arithmetic, stored back in the input's type.
"""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from triton.compiler.errors import CompilationError

BLOCK = 1024
CHUNK = 4096


@triton.jit
def cumsum_kernel(y_ptr, x_ptr, length, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * length
    cols = tl.arange(0, BLOCK)
    carry = 0.0
    for start in range(0, length, BLOCK):
        idx = start + cols
        mask = idx < length
        x = tl.load(x_ptr + row + idx, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + row + idx, (tl.cumsum(x, 0) + carry).to(y_ptr.dtype.element_ty), mask=mask)
        carry += tl.sum(x, 0)


@cache
def _block(length: int) -> int:
    """The block of a row of `length`, worked out once per length so a call pays a lookup, not the arithmetic."""
    return min(triton.next_power_of_2(length), BLOCK)


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32)
    cumsum_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=_block(x.shape[1]))
    return y


@triton.jit
def chunk_sums_kernel(sums_ptr, x_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    chunk = tl.program_id(0)
    first = chunk.to(tl.int64) * CHUNK
    cols = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, CHUNK, BLOCK):
        idx = first + start + cols
        total += tl.load(x_ptr + idx, mask=idx < n, other=0.0)
    tl.store(sums_ptr + chunk, tl.sum(total, 0))


@triton.jit
def scan_kernel(y_ptr, x_ptr, prefix_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    """Scan the chunk of this program from the inclusive sum of the chunks before it; with no prefix, one program
    scans the whole of `x`."""
    chunk = tl.program_id(0)
    first = chunk.to(tl.int64) * CHUNK
    carry = 0.0
    if prefix_ptr is not None:
        carry = tl.load(prefix_ptr + chunk - 1, mask=chunk > 0, other=0.0)
    cols = tl.arange(0, BLOCK)
    for start in range(0, CHUNK, BLOCK):
        idx = first + start + cols
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + idx, tl.cumsum(x, 0) + carry, mask=mask)
        carry += tl.sum(x, 0)


def prefix_sum(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    chunks = triton.cdiv(n, CHUNK)
    sums = torch.empty(chunks, device=x.device, dtype=torch.float32)
    chunk_sums_kernel[(chunks,)](sums, x, n, CHUNK=CHUNK, BLOCK=BLOCK)
    scan_kernel[(1,)](sums, sums, None, chunks, CHUNK=triton.cdiv(chunks, BLOCK) * BLOCK, BLOCK=BLOCK)
    y = torch.empty_like(x)
    scan_kernel[(chunks,)](y, x, sums, n, CHUNK=CHUNK, BLOCK=BLOCK)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(prefix_sum if x.ndim == 1 else cumsum_rows)(hold(x, "cuda"))
    data.check(to_numpy(y))
