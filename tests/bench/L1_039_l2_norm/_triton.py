"""KernelBench level 1, problem 39 in Triton: L2 normalization, each row divided by the square root of its sum of
squares.

One program per row, the row kernel of L1_023's Triton softmax after the fused softmax of the Triton tutorial
(python/tutorials/02-fused-softmax.py, revision v3.9.0), with the warp count of Liger-Kernel's calculate_settings
(src/liger_kernel/ops/utils.py, tag v0.8.5). A row of up to 16384 columns is loaded once and held in registers. A longer
row, such as the 65535 columns of mid and kb, sums its squares block by block into a float32 vector, then a second pass
divides each value; 16 warps per program keep few rows in flight per SM, so much of the second read hits L2 (a backward
second walk measured slower on the RTX 4090). int64 offsets; the square root and the division are correctly rounded."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 16384


@triton.jit
def l2_norm_kernel(y_ptr, x_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * n_cols
    cols = tl.arange(0, BLOCK)
    if n_cols <= BLOCK:
        mask = cols < n_cols
        x = tl.load(x_ptr + row + cols, mask=mask, other=0.0)
        tl.store(y_ptr + row + cols, tl.div_rn(x, tl.sqrt_rn(tl.sum(x * x, 0))), mask=mask)
    else:
        total = tl.zeros([BLOCK], tl.float32)
        for start in range(0, n_cols, BLOCK):
            x = tl.load(x_ptr + row + start + cols, mask=start + cols < n_cols, other=0.0)
            total += x * x
        norm = tl.sqrt_rn(tl.sum(total, 0))
        for start in range(0, n_cols, BLOCK):
            mask = start + cols < n_cols
            x = tl.load(x_ptr + row + start + cols, mask=mask)
            tl.store(y_ptr + row + start + cols, tl.div_rn(x, norm), mask=mask)


@cache
def _launch(n_cols: int) -> tuple[int, int]:
    """The block of a row of `n_cols` and Liger-Kernel's warp count for it (4, 8 from 2048, 16 from 8192), worked out
    once per row length."""
    block = min(triton.next_power_of_2(n_cols), BLOCK)
    return block, 16 if block >= 8192 else 8 if block >= 2048 else 4


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    block, warps = _launch(x.shape[1])
    l2_norm_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=block, num_warps=warps)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(l2_norm)(hold(x, "cuda"))))
