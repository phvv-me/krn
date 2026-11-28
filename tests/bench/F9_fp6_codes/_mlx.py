"""Feature folder F9 (fp6 codes) in MLX: each 6-bit code decoded under E2M3 and E3M2 and encoded back, ties to even, in
one compiled kernel. MLX has no fp6 type, frexp or ldexp: the decode scales the significand by a power of two built on
the float32 word, and the encode rounds the value to the quantum of its binade (from the exponent field, raised to the
least normal) with `mx.round` and rebuilds the fields."""

import mlx.core as mx
import numpy as np
from kbench import setup

FORMATS = ((2, 3, 1), (3, 2, 3))  # (exponent bits, mantissa bits, bias) of E2M3 and E3M2


def _power(exponent: mx.array) -> mx.array:
    """2 to each integer power, exact for the normal float32 range."""
    return ((exponent + 127) << 23).view(mx.float32)


def _decode(code: mx.array, exponent_bits: int, mantissa_bits: int, bias: int) -> mx.array:
    exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = code & ((1 << mantissa_bits) - 1)
    significand = mx.where(exponent == 0, mantissa, mantissa | (1 << mantissa_bits)).astype(mx.float32)
    magnitude = significand * _power(mx.maximum(exponent, 1) - bias - mantissa_bits)
    return mx.where((code >> (exponent_bits + mantissa_bits)) == 1, -magnitude, magnitude)


def _encode(value: mx.array, exponent_bits: int, mantissa_bits: int, bias: int) -> mx.array:
    clamped = mx.maximum(mx.abs(value), 2.0 ** (1 - bias))
    binade = ((clamped.view(mx.int32) >> 23) & 0xFF) - 127
    steps = mx.round(mx.abs(value) * _power(mantissa_bits - binade)).astype(mx.int32)
    magnitude = ((binade + bias - 1) << mantissa_bits) + steps
    negative = (value.view(mx.uint32) >> 31).astype(mx.int32)
    return magnitude | (negative << (exponent_bits + mantissa_bits))


@mx.compile
def _roundtrip(codes: mx.array) -> mx.array:
    columns = []
    for fields in FORMATS:
        value = _decode(codes, *fields)
        columns += [value, _encode(value, *fields).astype(mx.float32)]
    return mx.stack(columns, axis=1)


def roundtrip(codes: mx.array) -> mx.array:
    out = _roundtrip(codes)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(roundtrip)(mx.array(codes.astype(np.int32)))))
