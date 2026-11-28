import mpmath
import numpy as np

QUAD = np.dtype([("low", np.uint64), ("high", np.uint64)])
DIGITS = 112
BIAS = 16383
PRECISION = 400


def packed(values: list[mpmath.mpf]) -> np.ndarray:
    """The binary128 nearest each value, ties to even: a record of its 2 words, shape (n,)."""
    held = np.zeros(len(values), QUAD)
    with mpmath.workprec(PRECISION):
        for index, value in enumerate(values):
            exponent = int(mpmath.floor(mpmath.log(abs(value), 2)))
            fraction = int(mpmath.nint((abs(value) / mpmath.mpf(2) ** exponent - 1) * 2**DIGITS))
            bits = (int(value < 0) << 127) + ((exponent + BIAS) << DIGITS) + fraction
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
