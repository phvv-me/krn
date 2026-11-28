"""Correctness folder A1 in Triton: each program bins 1024 patterns by their low byte with tl.histogram, then adds its
256 counts into the u32, float16 and bfloat16 bins with tl.atomic_add, so the 64 programs collide on every bin. The
flat grid and mask of the vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0); tl.histogram and
tl.atomic_add from python/triton/language/core.py at the same revision. A program's counts (at most 1024) and every
bin's total (256) are exact in float16 and bfloat16."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024
BINS = 256


@triton.jit
def histogram_kernel(counts_ptr, halves_ptr, brains_ptr, codes_ptr, n, BLOCK: tl.constexpr, BINS: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    low = tl.load(codes_ptr + offsets, mask=mask, other=0).to(tl.int32) & 0xFF
    counts = tl.histogram(low, BINS, mask=mask)
    bins = tl.arange(0, BINS)
    tl.atomic_add(counts_ptr + bins, counts.to(tl.uint32))
    tl.atomic_add(halves_ptr + bins, counts.to(tl.float16))
    tl.atomic_add(brains_ptr + bins, counts.to(tl.bfloat16))


def histogram(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = codes.numel()
    bins = tuple(
        torch.zeros(BINS, dtype=dtype, device=codes.device) for dtype in (torch.uint32, torch.half, torch.bfloat16)
    )
    histogram_kernel[(triton.cdiv(n, BLOCK),)](*bins, codes, n, BLOCK=BLOCK, BINS=BINS)
    return bins


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    bins = bench(histogram)(hold(codes, "cuda"))
    data.check(np.stack([to_numpy(column).astype(np.float64) for column in bins], axis=1))
