"""How far one native result differs from another: bit mismatches, absolute, relative and ULP differences, and the
rows whose argmax moved."""

import numpy as np
from numpy.typing import NDArray

from krn._internals.dataclass import value

_INTEGERS: dict[np.dtype, type[np.unsignedinteger]] = {
    np.dtype(np.float16): np.uint16,
    np.dtype(np.float32): np.uint32,
    np.dtype(np.float64): np.uint64,
}


@value
class Difference:
    """The disagreement between a baseline and a candidate result over every element.

    bit_mismatches counts each element whose encoding differs, NaN payloads and signed zeros included. The absolute,
    relative and ULP maxima cover only pairs where both values are finite, and are zero when no pair is. ULP distance
    counts the representable values between two numbers, so +0 and -0 are 0 ULP apart while their bits differ.
    """

    elements: int
    bit_mismatches: int
    non_finite_mismatches: int
    max_absolute: float
    max_relative: float
    max_ulp: int

    def __post_init__(self) -> None:
        if not 0 <= self.non_finite_mismatches <= self.bit_mismatches <= self.elements:
            raise ValueError("mismatch counts must nest: non-finite within bit mismatches within elements")


def compare(baseline: NDArray[np.floating], candidate: NDArray[np.floating]) -> Difference:
    """Measure how `candidate` differs from `baseline` element by element, for one shape and one float dtype."""
    if baseline.shape != candidate.shape or baseline.dtype != candidate.dtype:
        raise ValueError("baseline and candidate must have one shape and one dtype")
    base, other = np.ravel(baseline), np.ravel(candidate)
    differs = base.view(_integer_type(base.dtype)) != other.view(_integer_type(base.dtype))
    finite = np.isfinite(base) & np.isfinite(other)
    magnitude_a, sign_a = _split(base)
    magnitude_b, sign_b = _split(other)
    ulp = np.where(
        sign_a == sign_b,
        np.maximum(magnitude_a, magnitude_b) - np.minimum(magnitude_a, magnitude_b),
        magnitude_a + magnitude_b,
    )
    absolute, relative = _finite_differences(base[finite].astype(np.float64), other[finite].astype(np.float64))
    return Difference(
        elements=base.size,
        bit_mismatches=int(np.count_nonzero(differs)),
        non_finite_mismatches=int(np.count_nonzero(differs & ~finite)),
        max_absolute=float(absolute.max(initial=0.0)),
        max_relative=float(relative.max(initial=0.0)),
        max_ulp=int(ulp[finite].max(initial=0)),
    )


def argmax_changes(baseline: NDArray[np.floating], candidate: NDArray[np.floating]) -> int:
    """How many rows of two (rows, classes) score matrices pick a different largest entry; ties go to the first index,
    as numpy's argmax does."""
    if baseline.shape != candidate.shape or baseline.ndim != 2:
        raise ValueError("argmax_changes needs two score matrices of one (rows, classes) shape")
    return int(np.count_nonzero(np.argmax(baseline, axis=1) != np.argmax(candidate, axis=1)))


def _integer_type(dtype: np.dtype) -> type[np.unsignedinteger]:
    """The unsigned integer that holds the bits of a float dtype krn compares."""
    try:
        return _INTEGERS[dtype]
    except KeyError:
        raise TypeError(f"no ULP measure for {dtype}: krn compares float16, float32 and float64") from None


def _split(values: NDArray[np.floating]) -> tuple[NDArray[np.uint64], NDArray[np.bool_]]:
    """Each value's magnitude bits and sign bit, widened to 64 bits so the arithmetic on them cannot overflow."""
    width = values.dtype.itemsize * 8
    bits = values.view(_integer_type(values.dtype)).astype(np.uint64)
    sign = (bits >> np.uint64(width - 1)).astype(np.bool_)
    magnitude = bits & np.uint64((1 << (width - 1)) - 1)
    return magnitude, sign


def _finite_differences(base: NDArray[np.float64], other: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
    """Absolute and relative differences of paired finite values; relative is zero where both values are zero."""
    with np.errstate(over="ignore"):
        absolute = np.abs(base - other)
    scale = np.maximum(np.abs(base), np.abs(other))
    relative = np.divide(absolute, scale, out=np.zeros_like(absolute), where=scale > 0)
    return absolute, relative
