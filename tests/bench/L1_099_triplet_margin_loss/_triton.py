"""KernelBench level 1, problem 99 in Triton: the triplet margin loss with margin 1, the mean over rows of max(0,
d(a, p) - d(a, n) + 1), with d the Euclidean norm of x - y + eps as torch's pairwise_distance defines it, in two
passes with a fixed order and no atomics.

Pass one is one program per row, the row-streaming reduction of L1_023's Triton softmax (after the fused softmax of
the Triton tutorial, python/tutorials/02-fused-softmax.py, revision v3.9.0): the row walks blocks of up to 4096
features, accumulating both sums of squares in float32 tiles with the masked lanes adding zero, and writes the clamped
difference of the two correctly rounded square roots into a buffer of row losses. Pass two is GM_05's: one program
folds the row losses 1024 at a time into a float32 tile, sums it and divides by the row count once. int64 offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

MARGIN, EPS = 1.0, 1e-6
BLOCK = 4096
FOLD = 1024


@triton.jit
def row_losses_kernel(loss_ptr, a_ptr, p_ptr, n_ptr, n_cols, margin, eps, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    row = r.to(tl.int64) * n_cols
    cols = tl.arange(0, BLOCK)
    to_positive = tl.zeros([BLOCK], dtype=tl.float32)
    to_negative = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        mask = start + cols < n_cols
        a = tl.load(a_ptr + row + start + cols, mask=mask)
        dp = tl.where(mask, a - tl.load(p_ptr + row + start + cols, mask=mask) + eps, 0.0)
        dn = tl.where(mask, a - tl.load(n_ptr + row + start + cols, mask=mask) + eps, 0.0)
        to_positive += dp * dp
        to_negative += dn * dn
    distance = tl.sqrt_rn(tl.sum(to_positive, 0)) - tl.sqrt_rn(tl.sum(to_negative, 0))
    tl.store(loss_ptr + r, tl.maximum(distance + margin, 0.0))


@triton.jit
def mean_kernel(y_ptr, partial_ptr, m, divisor, FOLD: tl.constexpr):
    acc = tl.zeros([FOLD], dtype=tl.float32)
    for start in range(0, m, FOLD):
        offsets = start + tl.arange(0, FOLD)
        acc += tl.load(partial_ptr + offsets, mask=offsets < m, other=0.0)
    tl.store(y_ptr, tl.div_rn(tl.sum(acc, 0), divisor))


def triplet(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    rows, features = anchor.shape
    block = min(triton.next_power_of_2(features), BLOCK)
    losses = anchor.new_empty(rows)
    y = anchor.new_empty(1)
    row_losses_kernel[(rows,)](
        losses, anchor, positive, negative, features, MARGIN, EPS, BLOCK=block, num_warps=8 if block >= 2048 else 4
    )
    mean_kernel[(1,)](y, losses, rows, float(rows), FOLD=FOLD, num_warps=4)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    anchor, positive, negative = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(triplet)(anchor, positive, negative)))
