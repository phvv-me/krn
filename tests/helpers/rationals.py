"""Fractions on the host, for tests/integration/test_rationals.py and test_rational_limits.py.

NumPy has no fraction type, so a `q64` array is a record of an int32 numerator and a uint32 denominator, and a
`q32` one of an int16 and a uint16. Python's `Fraction` is the reference, in lowest terms as a device holds one.
"""

from collections.abc import Sequence
from fractions import Fraction

import numpy as np

Q64 = np.dtype([("num", np.int32), ("den", np.uint32)])
Q32 = np.dtype([("num", np.int16), ("den", np.uint16)])
COUNT = 128


def records(values: Sequence[Fraction], dtype: np.dtype = Q64) -> np.ndarray:
    """Fractions as a record array of shape (n,): int32 over uint32 by default, in lowest terms."""
    held = np.zeros(len(values), dtype)
    held["num"], held["den"] = [value.numerator for value in values], [value.denominator for value in values]
    return held


def fractions(held: np.ndarray) -> list[tuple[int, int]]:
    """A record array of shape (n,) and any fraction dtype as its pairs of parts."""
    return [(int(num), int(den)) for num, den in zip(held["num"], held["den"], strict=True)]


def parts(values: Sequence[Fraction]) -> list[tuple[int, int]]:
    return [(value.numerator, value.denominator) for value in values]


def sample(seed: int, top: int = 1000, *, zero: bool = True) -> list[Fraction]:
    """`COUNT` seeded fractions with parts up to `top` behind 5 edges; `zero` keeps a zero among them."""
    rng = np.random.default_rng(seed)
    edges = [Fraction(0) if zero else Fraction(2), Fraction(1), Fraction(-1), Fraction(5, 2), Fraction(-7, 2)]
    nums, dens = rng.integers(-top, top + 1, COUNT), rng.integers(1, top + 1, COUNT)
    return edges + [Fraction(int(num) or 1, int(den)) for num, den in zip(nums, dens, strict=True)]
