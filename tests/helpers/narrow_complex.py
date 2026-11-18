"""What the arithmetic of `c8` and `c16` should give, for the tests of the types that compute by tables.

A `c8` is one byte, the code of its real part in the low 4 bits, and its operators are tables: each part of a result
is the exact fraction placed on the grid of an `f4e2m1`. A `c16` is 2 bytes, and its operators are written on its
parts, each operation of a part rounded once, so its reference follows the same steps through the grid of an
`f8e4m3fn`. The functions here build the operands, run the kernels of tests/kernels/tabled_callers.py on a device, and
say what each result should be.
"""

from fractions import Fraction

import ml_dtypes
import mpmath
import numpy as np

import krn

from ..kernels import tabled_callers as callers
from .narrow_grid import Grid

NIBBLES = np.dtype([("nibbles", np.uint8)])  # the host array of a `T.c8` tensor: both codes of a value in one byte
PAIRED = np.dtype([("real", ml_dtypes.float8_e4m3fn), ("imag", ml_dtypes.float8_e4m3fn)])  # that of a `T.c16` one


def byte_pairs() -> tuple[np.ndarray, np.ndarray]:
    """Every pair of `c8` values: 2 arrays of the dtype `NIBBLES` and shape (65536,)."""
    codes = np.arange(256, dtype=np.uint8)
    first, second = np.zeros(65536, NIBBLES), np.zeros(65536, NIBBLES)
    first["nibbles"], second["nibbles"] = np.repeat(codes, 256), np.tile(codes, 256)
    return first, second


def computed_bytes(device: krn.host.Device, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, ...]:
    """The results of `callers.computed_in_a_byte` on a device, as uint8 arrays.

    first, second: the dtype `NIBBLES`, shape (n,). The results are the 4 operators, shape (4, n), the negation and
    the conjugate of `first`, shape (2, n), the codes of its absolute value, shape (n,), and whether each pair is
    equal, bool of shape (n,)."""
    out, turned = np.zeros(4 * first.size, NIBBLES), np.zeros(2 * first.size, NIBBLES)
    size, same = np.zeros(first.size, ml_dtypes.float4_e2m1fn), np.zeros(first.size, np.bool_)
    callers.computed_in_a_byte[device](first, second, out, turned, size, same)
    return out["nibbles"].reshape(4, -1), turned["nibbles"].reshape(2, -1), size.view(np.uint8), same


def computed_pairs(device: krn.host.Device, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, ...]:
    """The results of `callers.computed_in_2_bytes` on a device.

    first, second: the dtype `PAIRED`, shape (n,). The results are the 4 operators, `PAIRED` of shape (4, n), the
    negation and the conjugate of `first`, `PAIRED` of shape (2, n), the codes of its absolute value, uint8 of shape
    (n,), and whether each pair is equal, bool of shape (n,)."""
    out, turned = np.zeros(4 * first.size, PAIRED), np.zeros(2 * first.size, PAIRED)
    size, same = np.zeros(first.size, ml_dtypes.float8_e4m3fn), np.zeros(first.size, np.bool_)
    callers.computed_in_2_bytes[device](first, second, out, turned, size, same)
    return out.reshape(4, -1), turned.reshape(2, -1), size.view(np.uint8), same


def drawn_pairs(seed: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """2 seeded arrays of `c16` values of the dtype `PAIRED` and shape (count,), every code of a part among them."""
    codes = np.random.default_rng(seed).integers(0, 256, (2, count, 2)).astype(np.uint8)
    return codes[0].copy().view(PAIRED).ravel(), codes[1].copy().view(PAIRED).ravel()


def every_byte() -> np.ndarray:
    """Every `c8` value: the dtype `NIBBLES`, shape (256,)."""
    return np.arange(256, dtype=np.uint8).view(NIBBLES)


def exact_byte(grid: Grid, operation: str, first: int, second: int, found: int) -> int:
    """The byte of `first operation second` for 2 bytes of `c8`.

    Each part is the exact fraction placed on the grid of an `f4e2m1`. A part that is exactly zero takes the sign of
    `found`, the byte a device gave: IEEE 754 fixes that sign and a fraction does not hold it."""
    ar, ai, br, bi = (Fraction(float(grid.values[code])) for code in (first & 15, first >> 4, second & 15, second >> 4))
    scale = br * br + bi * bi
    real, imag = {
        "add": (ar + br, ai + bi),
        "sub": (ar - br, ai - bi),
        "mul": (ar * br - ai * bi, ar * bi + ai * br),
        "div": ((ar * br + ai * bi) / (scale or 1), (ai * br - ar * bi) / (scale or 1)),
    }[operation]
    signs = (bool(found & 8) if real == 0 else real < 0, bool(found & 0x80) if imag == 0 else imag < 0)
    low = grid.placed(mpmath.mpf(real.numerator) / real.denominator, negative=signs[0])
    return low | grid.placed(mpmath.mpf(imag.numerator) / imag.denominator, negative=signs[1]) << 4


def parted(grid: Grid, operation: str, first: tuple[int, int], second: tuple[int, int]) -> tuple[int, int]:
    """The codes of the 2 parts of `first operation second` for 2 `c16` values, each given by the codes of its parts.

    Every operation of a part rounds once, in the order `krn.math.stored_rows` writes them: a product is 4 products
    and 2 sums, and a quotient is Smith's method, which divides by the larger part of the divisor first."""
    (ar, ai), (br, bi), step = first, second, grid.wanted
    if operation in ("add", "sub"):
        return step(operation, ar, br), step(operation, ai, bi)
    if operation == "mul":
        return step("sub", step("mul", ar, br), step("mul", ai, bi)), step(
            "add", step("mul", ar, bi), step("mul", ai, br)
        )
    if abs(grid.values[bi]) <= abs(grid.values[br]):
        ratio = step("div", bi, br)
        scale = step("add", br, step("mul", bi, ratio))
        return (
            step("div", step("add", ar, step("mul", ai, ratio)), scale),
            step("div", step("sub", ai, step("mul", ar, ratio)), scale),
        )
    ratio = step("div", br, bi)
    scale = step("add", step("mul", br, ratio), bi)
    return (
        step("div", step("add", step("mul", ar, ratio), ai), scale),
        step("div", step("sub", step("mul", ai, ratio), ar), scale),
    )


def root_codes(grid: Grid, reals: list[int], imags: list[int]) -> list[tuple[int, int]]:
    """The codes of the 2 parts of the square root of each complex value given by the codes of its parts.

    It is mpmath's root with each part placed on the grid; NumPy's root gives the sign of each part, which follows
    the sign of a zero imaginary part across the cut, and says where a part is a NaN."""
    wants = []
    for real, imag in zip(reals, imags, strict=True):
        parts = float(grid.values[real]), float(grid.values[imag])
        with np.errstate(all="ignore"):
            host = np.sqrt(np.complex128(complex(*parts)))
        root = (
            mpmath.sqrt(mpmath.mpc(*parts)) if np.isfinite(parts).all() else mpmath.mpc(abs(host.real), abs(host.imag))
        )
        real_code, imag_code = (
            grid.nan
            if np.isnan(found)
            else grid.placed(mpmath.mpf(min(abs(exact), float(grid.sizes[-1]))), negative=bool(np.signbit(found)))
            for exact, found in ((root.real, host.real), (root.imag, host.imag))
        )
        wants.append((real_code, imag_code))
    return wants
