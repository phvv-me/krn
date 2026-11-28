"""KernelBench level 1, problem 89 in Triton: the cumulative sum along each row, one program per row. The row is
scanned in blocks of up to 1024 elements with tl.cumsum, the block sized to the row as the fused softmax tutorial
(python/tutorials/02-fused-softmax.py) sizes it, and the block total is carried into the next block: the blocked loop
of the fused softmax, with the running state a sum. The sums return bfloat16 at bf16 and float32 for float32, fp8 and
fp4 inputs, fp4 decoded in the kernel."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from triton.compiler.errors import CompilationError

BLOCK = 1024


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
def _load(ptr, mask, fill, FP4: tl.constexpr):
    """The float32 values at `ptr` where `mask` holds and `fill` elsewhere, with fp4 codes decoded first."""
    raw = tl.load(ptr, mask=mask, other=0.0)
    value = raw.to(tl.float32)
    if FP4:
        value = _fp4_value(raw)
    return tl.where(mask, value, fill)


@triton.jit
def cumsum_kernel(y_ptr, x_ptr, length, BLOCK: tl.constexpr, FP4: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * length  # 2**31 elements and more fit in int64
    cols = tl.arange(0, BLOCK)
    carry = 0.0
    for start in range(0, length, BLOCK):
        idx = start + cols
        mask = idx < length
        x = _load(x_ptr + row + idx, mask, 0.0, FP4)
        tl.store(y_ptr + row + idx, (tl.cumsum(x, 0) + carry).to(y_ptr.dtype.element_ty), mask=mask)
        carry += tl.sum(x, 0)


@cache
def _block(length: int) -> int:
    """The block of a row of `length`, worked out once per length so a call pays a lookup, not the arithmetic."""
    return min(triton.next_power_of_2(length), BLOCK)


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32)
    cumsum_kernel[(x.shape[0],)](y, x, x.shape[1], BLOCK=_block(x.shape[1]), FP4=x.dtype == torch.uint8)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(cumsum_rows)(hold(x, "cuda"))
    data.check(to_numpy(y))
