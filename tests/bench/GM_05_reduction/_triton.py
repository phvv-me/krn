"""GPU MODE problem 5 in Triton: the sum of a float32 vector, in two passes with a fixed order and no atomics.

The flat block grid of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0) with the
body replaced by a reduction: each program sums its 4096-element block with one tl.sum into a buffer of partials, and
one program then folds the partials 1024 at a time into a float32 tile and sums it once; int64 offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 4096
FOLD = 1024


@triton.jit
def partial_sums_kernel(partial_ptr, x_ptr, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(partial_ptr + block, tl.sum(tl.load(x_ptr + offsets, mask=offsets < n, other=0.0), 0))


@triton.jit
def total_kernel(y_ptr, partial_ptr, m, FOLD: tl.constexpr):
    acc = tl.zeros([FOLD], dtype=tl.float32)
    for start in range(0, m, FOLD):
        offsets = start + tl.arange(0, FOLD)
        acc += tl.load(partial_ptr + offsets, mask=offsets < m, other=0.0)
    tl.store(y_ptr, tl.sum(acc, 0))


def total(x: torch.Tensor) -> torch.Tensor:
    m = triton.cdiv(x.numel(), BLOCK)
    partials = x.new_empty(m)
    y = x.new_empty(1)
    partial_sums_kernel[(m,)](partials, x, x.numel(), BLOCK=BLOCK, num_warps=8)
    total_kernel[(1,)](y, partials, m, FOLD=FOLD, num_warps=4)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(total)(hold(x, "cuda"))))
