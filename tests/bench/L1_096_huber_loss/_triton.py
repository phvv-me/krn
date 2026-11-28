"""KernelBench level 1, problem 96 in Triton: the smooth L1 (Huber) loss with beta 1, in two passes with a fixed order
and no atomics.

GM_05's two-pass sum, after the flat block grid of the Triton vector-add tutorial (python/tutorials/01-vector-add.py,
revision v3.9.0): each program sums the terms of its 4096-element block, 0.5 d^2 below one and |d| - 0.5 elsewhere,
with one tl.sum into a buffer of partials, and one program folds the partials 1024 at a time into a float32 tile, sums
it and divides by the count once; int64 offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 4096
FOLD = 1024


@triton.jit
def partial_sums_kernel(partial_ptr, p_ptr, t_ptr, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    d = tl.abs(tl.load(p_ptr + offsets, mask=mask, other=0.0) - tl.load(t_ptr + offsets, mask=mask, other=0.0))
    tl.store(partial_ptr + block, tl.sum(tl.where(d < 1.0, 0.5 * d * d, d - 0.5), 0))


@triton.jit
def mean_kernel(y_ptr, partial_ptr, m, divisor, FOLD: tl.constexpr):
    acc = tl.zeros([FOLD], dtype=tl.float32)
    for start in range(0, m, FOLD):
        offsets = start + tl.arange(0, FOLD)
        acc += tl.load(partial_ptr + offsets, mask=offsets < m, other=0.0)
    tl.store(y_ptr, tl.div_rn(tl.sum(acc, 0), divisor))


def huber(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    n = predictions.numel()
    m = triton.cdiv(n, BLOCK)
    partials = predictions.new_empty(m)
    y = predictions.new_empty(1)
    partial_sums_kernel[(m,)](partials, predictions, targets, n, BLOCK=BLOCK, num_warps=8)
    mean_kernel[(1,)](y, partials, m, float(n), FOLD=FOLD, num_warps=4)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    predictions, targets = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(huber)(predictions, targets)))
