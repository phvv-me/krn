"""Input families that expose a difference between two orders or tiles of one sum: each synthetic family stresses one
property of floating-point addition. `real` names the workload's own samples, which krn never generates."""

from collections.abc import Callable
from enum import StrEnum, auto

import numpy as np
from numpy.typing import NDArray


class InputFamily(StrEnum):
    """The stress each family applies: cancellation of a large pair, a wide exponent range, values on rounding
    midpoints, values at the range's ends, repeated values with zeros, and the workload's own real samples."""

    CANCELLATION = auto()
    WIDE_EXPONENT = auto()
    NEAR_TIES = auto()
    NEAR_EXTREMES = auto()
    SPARSE_DUPLICATES = auto()
    REAL = auto()


type _Builder = Callable[[np.random.Generator, np.finfo, int, int], NDArray[np.float64]]


def generate(family: InputFamily, rows: int, width: int, seed: int, dtype: np.dtype) -> NDArray:
    """A (rows, width) matrix of one synthetic family in `dtype`, the same for the same seed."""
    if family is InputFamily.REAL:
        raise ValueError("real workload samples come from the workload, not from krn's generator")
    values = _BUILDERS[family](np.random.default_rng(seed), np.finfo(dtype), rows, width)
    return values.astype(dtype)


def _cancellation(rng: np.random.Generator, info: np.finfo, rows: int, width: int) -> NDArray[np.float64]:
    """Each row holds +big and -big with small values between: the exact sum is the small values' sum, and a sum at
    the dtype's precision absorbs them next to big, so the order of the additions decides the result."""
    big = 2.0 ** (info.nmant + 2)
    small = rng.uniform(0.5, 1.5, size=(rows, width - 2))
    values = np.concatenate([np.full((rows, 1), big), small, np.full((rows, 1), -big)], axis=1)
    return rng.permuted(values, axis=1)


def _wide_exponent(rng: np.random.Generator, info: np.finfo, rows: int, width: int) -> NDArray[np.float64]:
    """Signed values spread over half the dtype's binades, so one row mixes magnitudes that each addition rounds."""
    half = (info.maxexp - 1) // 2
    exponents = rng.integers(-half, half + 1, size=(rows, width))
    signs = rng.choice([-1.0, 1.0], size=(rows, width))
    return signs * np.ldexp(rng.uniform(1.0, 2.0, size=(rows, width)), exponents)


def _near_ties(rng: np.random.Generator, info: np.finfo, rows: int, width: int) -> NDArray[np.float64]:
    """Values half a step above a number of the dtype in [1, 2), so the dtype rounds each one by a tie to the even
    neighbour: which way a sum rounds depends on how its additions were grouped."""
    odd = 2 * rng.integers(0, 2**info.nmant, size=(rows, width)) + 1
    return (odd * (float(info.eps) / 2) + 1.0).astype(np.float64)


def _near_extremes(rng: np.random.Generator, info: np.finfo, rows: int, width: int) -> NDArray[np.float64]:
    """Subnormals and the smallest normals on one side, and values a few steps under the largest finite number on the
    other, so products and sums underflow or overflow unless they are scaled."""
    exponents = rng.integers(0, info.nmant + 1, size=(rows, width))
    low = np.ldexp(float(info.tiny), -exponents)
    high = np.ldexp(float(info.max), -rng.integers(0, 4, size=(rows, width)))
    magnitudes = np.where(rng.random((rows, width)) < 0.5, low, high)
    return rng.choice([-1.0, 1.0], size=(rows, width)) * magnitudes


def _sparse_duplicates(rng: np.random.Generator, info: np.finfo, rows: int, width: int) -> NDArray[np.float64]:
    """Each row draws its entries from three values and zeros, so the same operands recur, and where they sit in a
    sum changes the rounding."""
    palette = rng.uniform(-1.0, 1.0, size=(rows, 3))
    values = np.take_along_axis(palette, rng.integers(0, 3, size=(rows, width)), axis=1)
    return np.where(rng.random((rows, width)) < 0.25, 0.0, values)


_BUILDERS: dict[InputFamily, _Builder] = {
    InputFamily.CANCELLATION: _cancellation,
    InputFamily.WIDE_EXPONENT: _wide_exponent,
    InputFamily.NEAR_TIES: _near_ties,
    InputFamily.NEAR_EXTREMES: _near_extremes,
    InputFamily.SPARSE_DUPLICATES: _sparse_duplicates,
}
