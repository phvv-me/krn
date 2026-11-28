"""Correctness folder F9 (fp6 codes) in Triton: every code of E2M3 and E3M2 decoded to float32 and re-encoded from that
value. Triton has no float6 type, and PTX's fp6 conversions (`cvt.rn.satfinite.e2m3x2.f32` and its inverse) need
sm_100a or newer, so the OCP MX closed form stands in for the cast both ways: the decode scales the code's significand
by a power of two built from bits, and the encode reads the value's binade from its float32 exponent field, rounds the
value to that binade's quantum with libdevice's `rint` (ties to even) and rebuilds the code's fields. One code per lane
and 1024 lanes per program, the elementwise kernel of the Triton vector-add tutorial
(python/tutorials/01-vector-add.py, revision v3.9.0); each lane writes its row of four columns."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy
from triton.language.extra.cuda import libdevice

BLOCK = 1024


@triton.jit
def _power_of_two(exponent):
    """2^exponent as float32, from its bits, for a normal exponent."""
    return ((exponent + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _decode(code, EXPONENT: tl.constexpr, MANTISSA: tl.constexpr, BIAS: tl.constexpr):
    """The float32 value of each 6-bit code, sign bit first; the code 32 is -0.0."""
    exponent = (code >> MANTISSA) & ((1 << EXPONENT) - 1)
    mantissa = code & ((1 << MANTISSA) - 1)
    significand = tl.where(exponent == 0, mantissa, mantissa | (1 << MANTISSA)).to(tl.float32)
    magnitude = significand * _power_of_two(tl.maximum(exponent, 1) - BIAS - MANTISSA)
    return tl.where((code >> (EXPONENT + MANTISSA)) == 1, -magnitude, magnitude)


@triton.jit
def _encode(value, EXPONENT: tl.constexpr, MANTISSA: tl.constexpr, BIAS: tl.constexpr):
    """The 6-bit code of each float32 value, rounded to nearest with ties to even within the format's range."""
    bits = value.to(tl.int32, bitcast=True)
    binade = tl.maximum(((bits >> 23) & 0xFF) - 127, 1 - BIAS)
    steps = libdevice.rint(tl.abs(value) * _power_of_two(MANTISSA - binade)).to(tl.int32)
    magnitude = ((binade + BIAS - 1) << MANTISSA) + steps
    return magnitude | (((bits >> 31) & 1) << (EXPONENT + MANTISSA))


@triton.jit
def roundtrip_kernel(out_ptr, codes_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    code = tl.load(codes_ptr + offsets, mask=mask).to(tl.int32)
    row = out_ptr + offsets * 4
    e2m3 = _decode(code, 2, 3, 1)
    e3m2 = _decode(code, 3, 2, 3)
    tl.store(row, e2m3, mask=mask)
    tl.store(row + 1, _encode(e2m3, 2, 3, 1).to(tl.float32), mask=mask)
    tl.store(row + 2, e3m2, mask=mask)
    tl.store(row + 3, _encode(e3m2, 3, 2, 3).to(tl.float32), mask=mask)


def roundtrip(codes: torch.Tensor) -> torch.Tensor:
    n = codes.numel()
    out = torch.empty((n, 4), dtype=torch.float32, device=codes.device)
    roundtrip_kernel[(triton.cdiv(n, BLOCK),)](out, codes, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(roundtrip)(hold(codes, "cuda"))))
