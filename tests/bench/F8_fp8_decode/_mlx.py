"""Feature folder F8 in MLX: each fp8 code decoded under e4m3fn, e4m3fnuz, e5m2 and e5m2fnuz. MLX has no fp8 types, so
each family is decoded from its fields, as common.py does: the significand times a power of two built on the float32
word (every fp8 value is exact in float32), then the family's NaN and infinity codes, in one compiled kernel."""

import mlx.core as mx
import numpy as np
from kbench import setup

FAMILIES = ((4, 3, 7, "fn"), (4, 3, 8, "fnuz"), (5, 2, 15, "ieee"), (5, 2, 16, "fnuz"))


def _power(exponent: mx.array) -> mx.array:
    """2 to each integer power, exact for the normal float32 range."""
    return ((exponent + 127) << 23).view(mx.float32)


def _decode(code: mx.array, exponent_bits: int, mantissa_bits: int, bias: int, style: str) -> mx.array:
    exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = code & ((1 << mantissa_bits) - 1)
    significand = mx.where(exponent == 0, mantissa, mantissa | (1 << mantissa_bits)).astype(mx.float32)
    magnitude = significand * _power(mx.maximum(exponent, 1) - bias - mantissa_bits)
    value = mx.where((code >> 7) == 1, -magnitude, magnitude)
    if style == "fnuz":
        return mx.where(code == 0x80, mx.nan, value)
    if style == "fn":
        return mx.where((code & 0x7F) == 0x7F, mx.nan, value)
    infinity = mx.where((code >> 7) == 1, -mx.inf, mx.inf)
    return mx.where(exponent == (1 << exponent_bits) - 1, mx.where(mantissa == 0, infinity, mx.nan), value)


@mx.compile
def _decoded(codes: mx.array) -> mx.array:
    return mx.stack([_decode(codes, *family) for family in FAMILIES], axis=1)


def decode(codes: mx.array) -> mx.array:
    out = _decoded(codes)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(decode)(mx.array(codes.astype(np.int32)))))
