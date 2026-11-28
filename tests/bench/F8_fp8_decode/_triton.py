"""Correctness folder F8 in Triton: every byte decoded under the four fp8 families. On sm_89 and newer, e4m3fn and e5m2
are Triton's own fp8 types (`tl.float8e4nv`, `tl.float8e5`), bitcast from the byte and widened with `.to(tl.float32)`.
float8e4nv does not exist below sm_89, so there the closed form of common.py stands in for both casts. It also stands
in for the fnuz families on every NVIDIA card, since their types (`tl.float8e4b8`, `tl.float8e5b16`) exist only on AMD
targets: the fields of the byte scaled by a power of two built from bits, with each family's own NaN and infinity
codes. One code per lane and 1024 lanes per program, the elementwise kernel of the Triton vector-add tutorial
(python/tutorials/01-vector-add.py, revision v3.9.0); each lane writes its row of four columns."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def _fields(code, MANTISSA: tl.constexpr, BIAS: tl.constexpr):
    """The exponent field, the mantissa field and the finite value of a code read with the given widths and bias."""
    exponent = (code & 0x7F) >> MANTISSA
    mantissa = code & ((1 << MANTISSA) - 1)
    significand = tl.where(exponent == 0, mantissa, mantissa | (1 << MANTISSA)).to(tl.float32)
    scale = ((tl.maximum(exponent, 1) - BIAS - MANTISSA + 127) << 23).to(tl.float32, bitcast=True)
    magnitude = significand * scale
    return exponent, mantissa, tl.where(code >= 0x80, -magnitude, magnitude)


@triton.jit
def _fnuz(code, MANTISSA: tl.constexpr, BIAS: tl.constexpr):
    """An fnuz code: no negative zero, no infinity, and the code 0x80 NaN."""
    _, _, value = _fields(code, MANTISSA, BIAS)
    return tl.where(code == 0x80, float("nan"), value)


@triton.jit
def _e4m3fn(code):
    """An e4m3fn code: no infinity, and NaN where the magnitude bits are all ones."""
    _, _, value = _fields(code, 3, 7)
    return tl.where((code & 0x7F) == 0x7F, float("nan"), value)


@triton.jit
def _e5m2(code):
    """An e5m2 code: IEEE-like, with infinities and NaNs in the all-ones exponent."""
    exponent, mantissa, value = _fields(code, 2, 15)
    special = tl.where(mantissa == 0, tl.where(code >= 0x80, float("-inf"), float("inf")), float("nan"))
    return tl.where(exponent == 31, special, value)


@triton.jit
def decode_kernel(out_ptr, codes_ptr, n_elements, BLOCK: tl.constexpr, NATIVE: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    codes = tl.load(codes_ptr + offsets, mask=mask)
    wide = codes.to(tl.int32)
    if NATIVE:
        e4m3fn = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        e5m2 = codes.to(tl.float8e5, bitcast=True).to(tl.float32)
    else:
        e4m3fn = _e4m3fn(wide)
        e5m2 = _e5m2(wide)
    row = out_ptr + offsets * 4
    tl.store(row, e4m3fn, mask=mask)
    tl.store(row + 1, _fnuz(wide, 3, 8), mask=mask)
    tl.store(row + 2, e5m2, mask=mask)
    tl.store(row + 3, _fnuz(wide, 2, 16), mask=mask)


def decode(codes: torch.Tensor, native: bool) -> torch.Tensor:
    n = codes.numel()
    out = torch.empty((n, 4), dtype=torch.float32, device=codes.device)
    decode_kernel[(triton.cdiv(n, BLOCK),)](out, codes, n, BLOCK=BLOCK, NATIVE=native)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    native = torch.cuda.get_device_capability() >= (8, 9)
    data.check(to_numpy(bench(decode)(hold(codes, "cuda"), native)))
