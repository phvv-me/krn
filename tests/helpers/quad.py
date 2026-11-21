"""binary128 values on the host, where NumPy has none: a record of the 2 words of each value, and mpmath's numbers.

An f128 array is `QUAD`, the low 64 bits first, as the device holds it. `packed` rounds mpmath numbers once to
binary128 and `unpacked` reads them back exactly, so a test compares a device's result with mpmath in units of the
last place of a binary128 (113 bits). Only normal, nonzero values are held: no test here needs another."""

import mpmath
import numpy as np

QUAD = np.dtype([("low", np.uint64), ("high", np.uint64)])
DIGITS = 112  # the bits after the leading one
BIAS = 16383
PRECISION = 400  # mpmath's working bits wherever a binary128 is read or written, well past the 113 it holds


def packed(values: list[mpmath.mpf]) -> np.ndarray:
    """The binary128 nearest each value, ties to even: a record of its 2 words, shape (n,)."""
    held = np.zeros(len(values), QUAD)
    with mpmath.workprec(PRECISION):
        for index, value in enumerate(values):
            exponent = int(mpmath.floor(mpmath.log(abs(value), 2)))
            fraction = int(mpmath.nint((abs(value) / mpmath.mpf(2) ** exponent - 1) * 2**DIGITS))
            bits = (int(value < 0) << 127) + ((exponent + BIAS) << DIGITS) + fraction  # a carry runs into the exponent
            held["low"][index], held["high"][index] = bits & (2**64 - 1), bits >> 64
    return held


def unpacked(held: np.ndarray) -> list[mpmath.mpf]:
    """The value each record of 2 words holds, exactly; shape (n,) in, n numbers out."""
    values = []
    with mpmath.workprec(PRECISION):
        for low, high in zip(held["low"].tolist(), held["high"].tolist(), strict=True):
            bits = high << 64 | low
            exponent, fraction = (bits >> DIGITS) & 0x7FFF, bits & (2**DIGITS - 1)
            size = (1 + mpmath.mpf(fraction) / 2**DIGITS) * mpmath.mpf(2) ** (exponent - BIAS)
            values.append(-size if bits >> 127 else size)
    return values


def places(got: mpmath.mpf, want: mpmath.mpf) -> float:
    """The distance from `got` to `want` in units of the last place of a binary128 at `want`."""
    with mpmath.workprec(PRECISION):
        unit = mpmath.mpf(2) ** (int(mpmath.floor(mpmath.log(abs(want), 2))) - DIGITS)
        return float(abs(got - want) / unit)
