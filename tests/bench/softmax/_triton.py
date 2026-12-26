"""The softmax and the log softmax of each row in Triton, one program per row, after the fused softmax of the Triton
tutorial (python/tutorials/02-fused-softmax.py, revision v3.9.0), with the block and warp count of Liger-Kernel's
calculate_settings (src/liger_kernel/ops/utils.py, tag v0.8.5).

A row that fits the block is loaded once and held in registers. A longer row, such as the 393216 columns of mid and kb,
streams through the blocks, carrying its running maximum and scaled sum, and a second pass writes the result. That of
the log softmax walks the blocks backwards, so its first reads hit the L2 lines the first pass read last. The softmax
takes blocks of 4096 columns and has the input's number type; the log softmax takes 16384 and libdevice's accurate exp
and log in place of Triton's approximate ones. The math is float32."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import best_device, hold, to_numpy
from triton.compiler.errors import CompilationError
from triton.language.extra.cuda import libdevice

BLOCK = 4096
LOG_BLOCK = 16384


@triton.jit
def _load(ptr, mask):
    """The float32 values at `ptr` where `mask` holds, and minus infinity elsewhere."""
    return tl.where(mask, tl.load(ptr, mask=mask, other=0.0).to(tl.float32), float("-inf"))


@triton.jit
def softmax_kernel(y_ptr, x_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * n_cols
    cols = tl.arange(0, BLOCK)
    element = y_ptr.dtype.element_ty
    if n_cols <= BLOCK:
        mask = cols < n_cols
        x = _load(x_ptr + row + cols, mask)
        e = tl.exp(x - tl.max(x, 0))
        tl.store(y_ptr + row + cols, (e / tl.sum(e, 0)).to(element), mask=mask)
    else:
        m = float("-inf")
        s = 0.0
        for start in range(0, n_cols, BLOCK):
            x = _load(x_ptr + row + start + cols, start + cols < n_cols)
            m_new = tl.maximum(m, tl.max(x, 0))
            s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
            m = m_new
        for start in range(0, n_cols, BLOCK):
            mask = start + cols < n_cols
            x = _load(x_ptr + row + start + cols, mask)
            tl.store(y_ptr + row + start + cols, (tl.exp(x - m) / s).to(element), mask=mask)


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
    """The block of a softmax over `n_cols` and its warp count, worked out once per row length."""
    block = min(triton.next_power_of_2(n_cols), BLOCK)
    return block, 8 if block >= 2048 else 4


@cache
def _log_launch(n_cols: int) -> tuple[int, int]:
    """The same of a log softmax: Liger-Kernel's count (4, 8 from 2048, 16 from 8192) for a row held in registers, 32
    for a streamed row, the fastest on the RTX 4090."""
    if n_cols > LOG_BLOCK:
        return LOG_BLOCK, 32
    block = triton.next_power_of_2(n_cols)
    return block, 16 if block >= 8192 else 8 if block >= 2048 else 4


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    block, warps = _launch(x.shape[1])
    softmax_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=block, num_warps=warps)
    return y


def log_softmax_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    block, warps = _log_launch(x.shape[1])
    log_softmax_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=block, num_warps=warps)
    return y


FUNCTIONS = {"softmax": softmax_rows, "log_softmax": log_softmax_rows}


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(FUNCTIONS[data.params["function"]])(hold(x, "cuda"))
    data.check(to_numpy(y))
