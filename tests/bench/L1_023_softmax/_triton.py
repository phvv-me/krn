"""KernelBench level 1, problem 23 in Triton: the softmax of each row, one program per row. The block is sized to the
row, the next power of two up to 4096 columns, with the warp count of Liger-Kernel's calculate_settings
(src/liger_kernel/ops/utils.py). A row that fits the block is loaded once and held in registers, the fused softmax of
the Triton tutorial (python/tutorials/02-fused-softmax.py); a longer row streams through the blocks, carrying its
running maximum and scaled sum, and a second pass writes the normalized values. The output has the input's number type,
with fp4 held as uint8 codes; the math is float32."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from triton.compiler.errors import CompilationError

BLOCK = 4096


@triton.jit
def _fp4_value(code):
    """The value of an e2m1 code: sign in bit 3, exponent in bits 1-2 and mantissa in bit 0 of the low nibble."""
    c = code.to(tl.int32) & 15
    e = (c >> 1) & 3
    m = (c & 1).to(tl.float32)
    scale = ((e + 125) << 23).to(tl.float32, bitcast=True)
    magnitude = tl.where(e == 0, 0.5 * m, (2.0 + m) * scale)
    return tl.where(c >= 8, -magnitude, magnitude)


@triton.jit
def _fp4_code(value):
    """The e2m1 code of a float32 value: the number of midpoints between the magnitudes 0 to 6 that |value| passes,
    each tie going to the even code, plus 8 for a negative value. A magnitude past 6 passes all seven, so it
    saturates at 6 by itself."""
    a = tl.abs(value)
    magnitude = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    return (magnitude + tl.where(value < 0, 8, 0)).to(tl.uint8)


@triton.jit
def _load(ptr, mask, fill, FP4: tl.constexpr):
    """The float32 values at `ptr` where `mask` holds and `fill` elsewhere, with fp4 codes decoded first."""
    raw = tl.load(ptr, mask=mask, other=0.0)
    value = raw.to(tl.float32)
    if FP4:
        value = _fp4_value(raw)
    return tl.where(mask, value, fill)


@triton.jit
def _store(ptr, value, mask, FP4: tl.constexpr):
    """Store a float32 value at `ptr` in the pointer's number type, as e2m1 codes when fp4."""
    if FP4:
        tl.store(ptr, _fp4_code(value), mask=mask)
    else:
        tl.store(ptr, value.to(ptr.dtype.element_ty), mask=mask)


@triton.jit
def softmax_kernel(y_ptr, x_ptr, n_cols, BLOCK: tl.constexpr, FP4: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * n_cols  # 2**31 elements and more fit in int64
    cols = tl.arange(0, BLOCK)
    if n_cols <= BLOCK:  # uniform across the program, and one constexpr fewer to bind per launch
        mask = cols < n_cols
        x = _load(x_ptr + row + cols, mask, float("-inf"), FP4)
        e = tl.exp(x - tl.max(x, 0))
        _store(y_ptr + row + cols, e / tl.sum(e, 0), mask, FP4)
    else:
        m = float("-inf")
        s = 0.0
        for start in range(0, n_cols, BLOCK):
            mask = start + cols < n_cols
            x = _load(x_ptr + row + start + cols, mask, float("-inf"), FP4)
            m_new = tl.maximum(m, tl.max(x, 0))
            s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
            m = m_new
        for start in range(0, n_cols, BLOCK):
            mask = start + cols < n_cols
            x = _load(x_ptr + row + start + cols, mask, float("-inf"), FP4)
            _store(y_ptr + row + start + cols, tl.exp(x - m) / s, mask, FP4)


@cache
def _launch(n_cols: int) -> tuple[int, int]:
    """The block of a row of `n_cols` and its warp count, worked out once per row length so a call pays a lookup, not
    the arithmetic."""
    block = min(triton.next_power_of_2(n_cols), BLOCK)
    return block, 8 if block >= 2048 else 4


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    block, warps = _launch(x.shape[1])
    softmax_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=block, FP4=x.dtype == torch.uint8, num_warps=warps)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(softmax_rows)(hold(x, "cuda"))
    data.check(to_numpy(y))
