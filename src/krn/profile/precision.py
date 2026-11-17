"""The measured error of a kernel against a reference, in units of the last place and in relative and absolute terms.

`error_report` compares two arrays; `measure` runs a kernel on inputs and evaluates a reference on the same inputs as
the kernel receives them. The reference is SciPy or NumPy in float64, rounded to the result's dtype before the
comparison, so an overflow matches infinity. CORE-MATH is the oracle the roadmap names; it is not in the environment, so
a function whose reference is a float64 library is measured against that library and says so in its docstring.
"""

from collections.abc import Callable

import numpy as np

from krn._internals.dataclass import value

type Apply = Callable[..., np.ndarray]
type Reference = Callable[..., np.ndarray]


@value
class PrecisionReport:
    """The error of one comparison. `max_relative` and `max_ulp` are taken over the finite references; `max_relative`
    covers the references above the floor only, so it is the relative error where the value is not tiny."""

    name: str
    samples: int
    max_ulp: float
    max_relative: float
    max_absolute: float
    placement_mismatches: int
    bound_failures: int

    @property
    def passed(self) -> bool:
        """True when every NaN and infinity sits where the reference has it, and every finite error is in the bound."""
        return self.placement_mismatches == 0 and self.bound_failures == 0


def _ordered(values: np.ndarray) -> np.ndarray:
    """The bit pattern of each float as an integer that increases with the value: negative floats are mirrored below
    zero, so the difference of two integers counts the representable values between the floats."""
    if values.dtype == np.float32:
        bits, mask = values.view(np.int32).astype(np.int64), 0x7FFFFFFF
    else:
        bits, mask = values.view(np.int64), 0x7FFFFFFFFFFFFFFF
    return np.where(bits < 0, -(bits & mask), bits)


def ulp_distance(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """The ULP distance of each pair in the dtype of `expected`: the number of representable values from one to the
    other, zero when they are equal, and infinity when exactly one of them is NaN."""
    got = actual.astype(expected.dtype)
    distance = np.abs(_ordered(got) - _ordered(expected)).astype(np.float64)
    both_nan = np.isnan(got) & np.isnan(expected)
    one_nan = np.isnan(got) ^ np.isnan(expected)
    return np.where(both_nan, 0.0, np.where(one_nan, np.inf, distance))


def error_report(
    actual: np.ndarray, expected: np.ndarray, *, rtol: float = 0.0, atol: float = 0.0, name: str = ""
) -> PrecisionReport:
    """The error of `actual` against `expected`. Each finite reference must be within `rtol` of its size, or within
    `rtol * atol` where it is smaller than `atol`; a NaN or an infinity must sit where the reference has it. The
    reference is rounded to the dtype of `actual` before the comparison."""
    with np.errstate(over="ignore"):
        actual, expected = np.ravel(actual), np.ravel(expected).astype(actual.dtype)
    got, want = actual.astype(np.float64), expected.astype(np.float64)
    placement = (np.isnan(got) != np.isnan(want)) | (np.isinf(got) != np.isinf(want))
    finite = np.isfinite(want)
    error = np.abs(got[finite] - want[finite])
    magnitude = np.abs(want[finite])
    above = magnitude > atol
    relative = error[above] / magnitude[above]
    ulp = ulp_distance(actual[finite], expected[finite])
    return PrecisionReport(
        name=name,
        samples=int(want.size),
        max_ulp=float(ulp.max(initial=0.0)),
        max_relative=float(relative.max(initial=0.0)),
        max_absolute=float(error.max(initial=0.0)),
        placement_mismatches=int(np.count_nonzero(placement)),
        bound_failures=int(np.count_nonzero(error > rtol * np.maximum(magnitude, atol))),
    )


def measure(
    name: str,
    apply: Apply,
    reference: Reference,
    inputs: tuple[np.ndarray, ...],
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
) -> PrecisionReport:
    """The error of `apply(*inputs)` against `reference` on the same inputs, which the reference receives widened from
    their dtype, so it sees exactly the values the kernel sees."""
    expected = reference(*(array.astype(np.float64) for array in inputs))
    return error_report(apply(*inputs), expected, rtol=rtol, atol=atol, name=name)
