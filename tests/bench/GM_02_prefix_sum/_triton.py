"""GPU MODE problem 2 in Triton: the inclusive prefix sum of one long vector, split into chunks.

One row holds too few programs for L1_089's row scan, so the vector is cut into 4096-element chunks, the
reduce-then-scan of L1_089's _triton_autotune.py (Merrill and Garland, NVIDIA NVR-2016-002, without the look-back) with
the blocked loop of the fused softmax tutorial (python/tutorials/02-fused-softmax.py, revision v3.9.0): one program a
chunk sums it, one program scans the chunk sums in 1024-element blocks with tl.cumsum and a carry, and one program a
chunk scans it from the inclusive sum of the chunks before it; int64 offsets, float32 arithmetic for every input type,
stored back in the input's type."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 1024
CHUNK = 4096


@triton.jit
def chunk_sums_kernel(sums_ptr, x_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    chunk = tl.program_id(0)
    first = chunk.to(tl.int64) * CHUNK  # 2**31 elements and more fit in int64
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
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(prefix_sum)(hold(x, "cuda"))))
