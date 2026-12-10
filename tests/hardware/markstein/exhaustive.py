"""Every float32 dividend against a set of divisors: the divide `a / d` beside the reciprocal's product corrected by two
fused multiply-adds, `q = a * r` then `fma(fma(q, -d, a), r, q)` with `r = 1 / d` (Markstein), compared bit for bit.

A mismatch counts as normal where the divide's quotient is a finite normal number, as tiny where it is subnormal or
zero, and as special where it is infinite or NaN (two NaNs agree). The guarded quotient takes the corrected one only
for dividends with `lo <= |a| <= hi`, bounds a row computes once from its divisor, and the divide elsewhere: `lo`
keeps the remainder `a - q * d` above the subnormal range (2**-102) and the quotient normal, `hi` keeps the first
product finite. The claim is that the guarded quotient never differs from the divide.
Divisors span every binade whose reciprocal is normal: significands 1, the largest below 2, and some drawn with a seed.

argv: how many binades to skip between two tested ones (1 tests all 252), the folder where the first launch keeps its
PTX and SASS, and how many significands a binade draws beside 1 and the largest (6 by default)."""

import logging
import sys

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import math as kmath
from krn import types as T

logging.basicConfig(level=logging.INFO, format="%(message)s")
SPAN = 4096
SMALLEST_NORMAL = 1.1754943508222875e-38  # 2**-126, written as a literal so a kernel reads it
EXACT_REMAINDER = np.float32(2.0**-102)
LARGEST = np.float32(np.finfo(np.float32).max)


@kernel
def mismatches(
    normal: Vector[T.u32],
    tiny: Vector[T.u32],
    special: Vector[T.u32],
    guarded: Vector[T.u32],
    low: Vector[T.u32],
    high: Vector[T.u32],
    divisor: T.f32,
    inverse: T.f32,
    lo: T.f32,
    hi: T.f32,
) -> None:
    for i in items(normal):
        wrong_normal = 0
        wrong_tiny = 0
        wrong_special = 0
        wrong_guarded = 0
        least = 4294967295
        most = 0
        for k in range(SPAN):
            a = kmath.bitcast(T.u32(i) * SPAN + k, T.f32)
            exact = a / divisor
            first = a * inverse
            corrected = kmath.fma(kmath.fma(first, -divisor, a), inverse, first)
            nan = exact != exact and corrected != corrected
            if kmath.bitcast(exact, T.u32) != kmath.bitcast(corrected, T.u32) and not nan:
                size = abs(exact)
                if lo <= abs(a) and abs(a) <= hi:
                    wrong_guarded += 1
                if size != size or size == kmath.inf:
                    wrong_special += 1
                elif size < SMALLEST_NORMAL:
                    wrong_tiny += 1
                else:
                    wrong_normal += 1
                    magnitude = kmath.bitcast(abs(a), T.u32)
                    least = min(least, magnitude)
                    most = max(most, magnitude)
        normal[i] = wrong_normal
        tiny[i] = wrong_tiny
        special[i] = wrong_special
        guarded[i] = wrong_guarded
        low[i] = least
        high[i] = most


def divisors(stride: int, draws: int) -> list[float]:
    """Each tested binade's divisors, both signs of the first."""
    rng = np.random.default_rng(20261206)
    found = []
    for exponent in range(-126, 126, stride):
        significands = [1.0, 2.0 - 2.0**-23, *(1.0 + rng.integers(1, 2**23, draws) / 2.0**23)]
        found += [float(np.float32(s * 2.0**exponent)) for s in significands]
    return [*found, -found[0]]


def bounds(divisor: np.float32) -> tuple[np.float32, np.float32]:
    """The dividends' bounds for the corrected quotient, in float32 as a kernel computes them once a row."""
    size = abs(divisor)
    with np.errstate(over="ignore", under="ignore"):
        return max(EXACT_REMAINDER, np.float32(2.0**-125) * size), min(LARGEST, LARGEST * size * np.float32(1 - 2**-22))


def magnitude(bits: int) -> str:
    return f"{float(np.uint32(bits).view(np.float32)):.3e}"


device = next(each for each in krn.devices() if each.kind == "gpu")
count = 2**32 // SPAN
outputs = tuple(krn.empty((count,), dtype=T.u32, device=device) for _ in range(6))
totals = np.zeros(4, dtype=np.int64)
tested = divisors(int(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else 6)
keep = {"debug.keep": frozenset({"ptx", "sass"}), "debug.dump_dir": sys.argv[2]}
for index, d in enumerate(tested):
    divisor = np.float32(d)
    with krn.configure(**(keep if index == 0 else {})):
        mismatches(*outputs, divisor, np.float32(1) / divisor, *bounds(divisor))
    counts = [int(each.numpy().astype(np.int64).sum()) for each in outputs[:4]]
    totals += counts
    low, high = outputs[4].numpy().min(), outputs[5].numpy().max()
    span = f", |a| {magnitude(low)} to {magnitude(high)}" if counts[0] else ""
    logging.info("divisor %r: normal %d, tiny %d, special %d, guarded %d%s", float(divisor), *counts, span)
logging.info("%d divisors, 2**32 dividends each: normal %d, tiny %d, special %d, guarded %d", len(tested), *totals)
