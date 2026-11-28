"""GPU MODE problem 3 in Triton: the counts of 256 byte codes. Each program truncates STEPS blocks of BLOCK codes to
int32, sums their block-local histograms from `tl.histogram` in registers, the ragged tail excluded by its mask, then
adds its 256 counts into the global counts with one relaxed atomic add per bin, never one per element. The flat 1-D
grid and int64 offsets follow the vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). BLOCK,
STEPS and the warps are the fastest of BLOCK 1024 to 8192, STEPS 1, 4 or 16 and 4 or 8 warps at 2^24 codes on the
RTX 4090, ties within 1% going to the smaller span (BLOCK times STEPS), then the smaller block."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BINS, BLOCK, STEPS, WARPS = 256, 1024, 16, 8


@triton.jit
def histogram_kernel(counts_ptr, codes_ptr, n, BINS: tl.constexpr, BLOCK: tl.constexpr, STEPS: tl.constexpr):
    start = tl.program_id(0).to(tl.int64) * BLOCK * STEPS  # 2**31 elements and more fit in int64
    hist = tl.zeros([BINS], dtype=tl.int32)
    for step in tl.static_range(STEPS):
        offsets = start + step * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        hist += tl.histogram(tl.load(codes_ptr + offsets, mask=mask).to(tl.int32), BINS, mask=mask)
    tl.atomic_add(counts_ptr + tl.arange(0, BINS), hist, sem="relaxed")


def histogram(codes: torch.Tensor) -> torch.Tensor:
    n = codes.numel()
    counts = torch.zeros(BINS, device=codes.device, dtype=torch.int32)
    histogram_kernel[(triton.cdiv(n, BLOCK * STEPS),)](
        counts, codes, n, BINS=BINS, BLOCK=BLOCK, STEPS=STEPS, num_warps=WARPS
    )
    return counts


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(histogram)(hold(codes, "cuda"))))
