"""Correctness folder F9 (fp4 pairs) in krn: each byte of the input holds two E2M1 codes, low nibble first. The kernel
reads each nibble as an unsigned integer and decodes it with the E2M1 closed form in integer and float32 arithmetic.
krn holds an fp4 element one code to a byte and cannot reinterpret a nibble as one (`bitcast` refuses 4-bit floats),
so the pair is decoded from its bits here; the packed device image of 4-bit integers is an integration case."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.math import where


@kernel
def e2m1_value(code: T.u32) -> T.f32:
    """The value of one 4-bit E2M1 code: 2^(E-1) * (1 + M/2) for E > 0, else M/2, negated by the sign bit."""
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = magnitude & 1
    doubled = where(exponent == 0, mantissa, ((2 + mantissa) << exponent) >> 1)
    value = doubled.to(T.f32) * 0.5
    return where(code >= 8, -value, value)


@kernel
def decode_pairs(codes: Vector[T.u8], low: Vector[T.f32], high: Vector[T.f32]) -> None:
    for i in items(codes):
        byte = codes[i].to(T.u32)
        low[i] = e2m1_value(byte & 15)
        high[i] = e2m1_value((byte >> 4) & 15)


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        x = krn.tensor(codes, device=device)
        low, high = krn.empty(codes.size, dtype=T.f32, device=device), krn.empty(codes.size, dtype=T.f32, device=device)
        bench(decode_pairs)(x, low, high)
        out = np.stack([low.numpy(), high.numpy()], axis=1).astype(np.float64)
        np.testing.assert_array_equal(np.signbit(out), np.signbit(data.expected), err_msg=f"zero signs on {device}")
        data.check(out)
