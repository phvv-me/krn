"""Correctness folder F8 in krn: every byte decoded under the four fp8 families, against the closed form of common.py.
e4m3fn and e5m2 are krn element types, so their codes are widened with `.to(T.f32)`. The two fnuz families have no
NVIDIA or Apple device representation, so the closed form stands in for them: the fields of the byte scaled by a power
of two, with the one NaN code 0x80."""

import ml_dtypes
import numpy as np
from kbench import setup

import krn
from krn import Matrix, Vector, items, kernel, math
from krn import types as T
from krn.math import where


@kernel
def fnuz(code: T.i32, mantissa_bits: int, bias: int) -> T.f32:
    """An fnuz code: no negative zero, no infinity, and the code 0x80 NaN."""
    exponent = (code & 127) >> mantissa_bits
    mantissa = code & ((1 << mantissa_bits) - 1)
    significand = where(exponent == 0, mantissa, mantissa | (1 << mantissa_bits)).to(T.f32)
    magnitude = math.ldexp(significand, math.max(exponent, 1) - bias - mantissa_bits)
    return where(code == 128, math.nan, where(code > 128, -magnitude, magnitude))


@kernel
def decode(e4m3: Vector[T.f8e4m3fn], e5m2: Vector[T.f8e5m2], codes: Vector[T.u8], out: Matrix[T.f32]) -> None:
    for i in items(codes):
        code = codes[i].to(T.i32)
        out[i, 0] = e4m3[i].to(T.f32)
        out[i, 1] = fnuz(code, 3, 8)
        out[i, 2] = e5m2[i].to(T.f32)
        out[i, 3] = fnuz(code, 2, 16)


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        kinds = (ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2)
        e4m3, e5m2 = (krn.tensor(codes.view(kind), device=device) for kind in kinds)
        out = krn.empty((codes.size, 4), dtype=T.f32, device=device)
        bench(decode)(e4m3, e5m2, krn.tensor(codes, device=device), out)
        data.check(out.numpy().astype(np.float64))
