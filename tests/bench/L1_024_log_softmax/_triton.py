"""KernelBench level 1, problem 24 in Triton: the log softmax of each row, x - max - log(sum of exp(x - max)).

One program per row, L1_023's Triton softmax after the fused softmax of the Triton tutorial
(python/tutorials/02-fused-softmax.py, revision v3.9.0), with the block and warp count of Liger-Kernel's
calculate_settings (src/liger_kernel/ops/utils.py, tag v0.8.5). A row of up to 16384 columns is loaded once and held in
registers. A longer row, such as the 393216 columns of mid and kb, streams through the blocks with 32 warps, carrying
its running maximum and scaled sum, then a second pass walks the blocks backwards, so its first reads hit the L2 lines
the first pass read last, and writes each value minus the row's shift. int64 offsets; float32 math, with libdevice's
accurate exp and log in place of Triton's approximate ones."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 16384


@triton.jit
def log_softmax_kernel(y_ptr, x_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * n_cols
    cols = tl.arange(0, BLOCK)
    if n_cols <= BLOCK:
        mask = cols < n_cols
        x = tl.load(x_ptr + row + cols, mask=mask, other=float("-inf"))
        m = tl.max(x, 0)
        shift = m + libdevice.log(tl.sum(libdevice.exp(x - m), 0))
        tl.store(y_ptr + row + cols, x - shift, mask=mask)
    else:
        m = float("-inf")
        s = 0.0
        for start in range(0, n_cols, BLOCK):
            x = tl.load(x_ptr + row + start + cols, mask=start + cols < n_cols, other=float("-inf"))
            m_new = tl.maximum(m, tl.max(x, 0))
            s = s * libdevice.exp(m - m_new) + tl.sum(libdevice.exp(x - m_new), 0)
            m = m_new
        shift = m + libdevice.log(s)
        blocks = tl.cdiv(n_cols, BLOCK)
        for i in range(0, blocks):
            offs = (blocks - 1 - i) * BLOCK + cols
            mask = offs < n_cols
            tl.store(y_ptr + row + offs, tl.load(x_ptr + row + offs, mask=mask) - shift, mask=mask)


@cache
def _launch(n_cols: int) -> tuple[int, int]:
    """The block of a row of `n_cols` and its warp count, worked out once per row length: Liger-Kernel's count (4, 8
    from 2048, 16 from 8192) for a row held in registers, 32 for a streamed row, the fastest on the RTX 4090."""
    if n_cols > BLOCK:
        return BLOCK, 32
    block = triton.next_power_of_2(n_cols)
    return block, 16 if block >= 8192 else 8 if block >= 2048 else 4


def log_softmax_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    block, warps = _launch(x.shape[1])
    log_softmax_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=block, num_warps=warps)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(log_softmax_rows)(hold(x, "cuda"))))
