"""Correctness folder F8: each fp8 code decoded from its fields in closed form, with no library.

A code is a sign bit, an exponent field of `exponent_bits` and a mantissa field of `mantissa_bits`. Its value is
(-1)^sign * (1 + mantissa / 2^m) * 2^(exponent - bias) when the exponent field is nonzero, and
(-1)^sign * (mantissa / 2^m) * 2^(1 - bias) for the subnormals. The families differ in their special codes: e4m3fn has
no infinity and its NaN is the all-ones magnitude; the fnuz families have no negative zero and a single NaN, the code
0x80; e5m2 is IEEE-like with infinities and NaNs in its all-ones exponent. The reference decodes each input code under
each family, so its output has one row per code and one column per family, in the order of FAMILIES.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Family:
    """One fp8 family: its field widths, its bias and the codes it reserves for NaN and infinity."""

    name: str
    exponent_bits: int
    mantissa_bits: int
    bias: int
    style: str  # "fn": NaN is the all-ones magnitude; "fnuz": NaN is the 0x80 code; "ieee": all-ones exponent


FAMILIES = (
    Family("e4m3fn", 4, 3, 7, "fn"),
    Family("e4m3fnuz", 4, 3, 8, "fnuz"),
    Family("e5m2", 5, 2, 15, "ieee"),
    Family("e5m2fnuz", 5, 2, 16, "fnuz"),
)


def decode(family: Family, code: int) -> float:
    """The value of one code of `family`, exact in float64, with NaN for the NaN codes and inf for e5m2's infinities."""
    if family.style == "fnuz" and code == 0x80:
        return float("nan")
    sign = -1.0 if code >> 7 else 1.0
    exponent = (code >> family.mantissa_bits) & ((1 << family.exponent_bits) - 1)
    mantissa = code & ((1 << family.mantissa_bits) - 1)
    top = (1 << family.exponent_bits) - 1
    if family.style == "fn" and exponent == top and mantissa == (1 << family.mantissa_bits) - 1:
        return float("nan")
    if family.style == "ieee" and exponent == top:
        return sign * float("inf") if mantissa == 0 else float("nan")
    scale = 2.0 ** (1 - family.bias) if exponent == 0 else 2.0 ** (exponent - family.bias)
    fraction = mantissa / (1 << family.mantissa_bits) if exponent == 0 else 1 + mantissa / (1 << family.mantissa_bits)
    return sign * fraction * scale


def reference(codes: np.ndarray) -> np.ndarray:
    """The closed-form decode of each code of `codes` under each family: shape (codes, families), float64, NaN in
    place."""
    return np.array([[decode(family, int(code)) for family in FAMILIES] for code in codes], np.float64)
