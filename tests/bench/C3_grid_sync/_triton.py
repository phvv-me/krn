"""Correctness folder C3 (grid sync) in Triton: every lane stores its integer part plus one, then each lane sums what
every block stored at its position. Triton has no grid barrier and no cooperative launch, so the boundary between two
launches stands in for grid.sync: the first stores, the second reads every block's stores. One block of 256 lanes per
program, the flat grid of the vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0).
The integer inputs are prepared on the host."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.C3_grid_sync.common import padded_words

THREADS = 256


@triton.jit
def store_kernel(stored_ptr, x_ptr, THREADS: tl.constexpr):
    offsets = tl.program_id(0) * THREADS + tl.arange(0, THREADS)
    tl.store(stored_ptr + offsets, tl.load(x_ptr + offsets) + 1)


@triton.jit
def sum_kernel(out_ptr, stored_ptr, blocks, THREADS: tl.constexpr):
    lanes = tl.arange(0, THREADS)
    total = tl.zeros([THREADS], tl.int32)
    for block in range(blocks):
        total += tl.load(stored_ptr + block * THREADS + lanes)
    tl.store(out_ptr + tl.program_id(0) * THREADS + lanes, total)


def grid_sum(x: torch.Tensor) -> torch.Tensor:
    blocks = x.numel() // THREADS
    stored, out = torch.empty_like(x), torch.empty_like(x)
    store_kernel[(blocks,)](stored, x, THREADS=THREADS, num_warps=8)
    sum_kernel[(blocks,)](out, stored, blocks, THREADS=THREADS, num_warps=8)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (values,) = data.inputs
    x = hold(padded_words(values), "cuda")
    data.check(to_numpy(bench(grid_sum)(x)).astype(np.float64)[: values.size])
