"""KernelBench level 1, problem 95 in Triton: the cross entropy loss, the mean over rows of logsumexp(logits) minus the
logit of the target class, in two passes with a fixed order and no atomics.

Pass one is one program per row, L1_024's log softmax (after the fused softmax of the Triton tutorial,
python/tutorials/02-fused-softmax.py, revision v3.9.0): the row streams through blocks of up to 4096 columns,
carrying its online maximum and scaled sum, and the program writes the row's log-sum-exp minus the logit of its class,
floor(u times classes) clipped to the last class as `_torch.py` derives it, into a buffer of row losses. Pass two is
GM_05's: one program folds the row losses 1024 at a time into a float32 tile, sums it and divides by the row count
once. int64 offsets; libdevice's accurate exp and log in place of Triton's approximate ones."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 4096
FOLD = 1024


@triton.jit
def row_losses_kernel(loss_ptr, x_ptr, t_ptr, n_cols, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    row = r.to(tl.int64) * n_cols
    cols = tl.arange(0, BLOCK)
    m = float("-inf")
    s = 0.0
    for start in range(0, n_cols, BLOCK):
        x = tl.load(x_ptr + row + start + cols, mask=start + cols < n_cols, other=float("-inf"))
        m_new = tl.maximum(m, tl.max(x, 0))
        s = s * libdevice.exp(m - m_new) + tl.sum(libdevice.exp(x - m_new), 0)
        m = m_new
    label = tl.minimum(tl.floor(tl.load(t_ptr + r) * n_cols).to(tl.int64), n_cols - 1)
    tl.store(loss_ptr + r, m + libdevice.log(s) - tl.load(x_ptr + row + label))


@triton.jit
def mean_kernel(y_ptr, partial_ptr, m, divisor, FOLD: tl.constexpr):
    acc = tl.zeros([FOLD], dtype=tl.float32)
    for start in range(0, m, FOLD):
        offsets = start + tl.arange(0, FOLD)
        acc += tl.load(partial_ptr + offsets, mask=offsets < m, other=0.0)
    tl.store(y_ptr, tl.div_rn(tl.sum(acc, 0), divisor))


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    rows, classes = logits.shape
    block = min(triton.next_power_of_2(classes), BLOCK)
    losses = logits.new_empty(rows)
    y = logits.new_empty(1)
    row_losses_kernel[(rows,)](losses, logits, targets, classes, BLOCK=block, num_warps=8 if block >= 2048 else 4)
    mean_kernel[(1,)](y, losses, rows, float(rows), FOLD=FOLD, num_warps=4)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    logits, targets = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(cross_entropy)(logits, targets)))
