"""`math.polyval` and `math.chebval` on every device, in every float type the device has.

The reference is independent of krn: mpmath evaluates the same sum at 40 digits, the polynomial from its powers and the
Chebyshev series from cos(k acos(x)), so neither Horner's rule nor Clenshaw's recurrence is its method. A result is
held to the rounding of the method the docstrings name: a few units of the last place of the sum of the absolute terms.
"""

from collections.abc import Callable, Sequence
from functools import partial

import ml_dtypes
import mpmath
import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import CaptureError

pytestmark = pytest.mark.hardware

POWERS = (0.5, -1.25, 0.75, 2.0, -0.125, 0.0625, 3.5)
CHEBYSHEV = (0.9417855977954946, 0.004415381324841007, 0.05685043681599363, -0.00421983539641856, 0.0013268081812124603)
FLOATS = {"f16": np.float16, "bf16": ml_dtypes.bfloat16, "f32": np.float32, "f64": np.float64}


@kernel
def powers[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.polyval(x[i], (0.5, -1.25, 0.75, 2.0, -0.125, 0.0625, 3.5))


@kernel
def series[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.chebval(
            x[i],
            (
                0.9417855977954946,
                0.004415381324841007,
                0.05685043681599363,
                -0.00421983539641856,
                0.0013268081812124603,
            ),
        )


@kernel
def series_of_an_expression[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.chebval(2.0 * x[i] - 1.0, (0.25, -0.5, 0.125))


@kernel
def one_coefficient[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.polyval(x[i], (1.0,))


@kernel
def named_coefficients[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    coefficients = (1.0, 0.5, 0.25)
    for i in items(x.shape[0]):
        out[i] = math.polyval(x[i], coefficients)


def _sample(dtype: type[np.generic]) -> np.ndarray:
    """Points of [-1, 1] in the type, with the ends and zero."""
    points = np.random.default_rng(2026).uniform(-1.0, 1.0, 509)
    return np.concatenate([points, [-1.0, 0.0, 1.0]]).astype(dtype)


def _exact_powers(x: float) -> tuple[mpmath.mpf, mpmath.mpf]:
    """The polynomial of `POWERS` at x and the sum of its absolute terms."""
    terms = [mpmath.mpf(c) * mpmath.mpf(x) ** k for k, c in enumerate(POWERS)]
    return mpmath.fsum(terms), mpmath.fsum(abs(term) for term in terms)


def _exact_series(x: float, coefficients: Sequence[float]) -> tuple[mpmath.mpf, mpmath.mpf]:
    """The Chebyshev series at x and the sum of its absolute coefficients.

    x is in [-1, 1], and each T(k) is cos(k acos(x))."""
    angle = mpmath.acos(mpmath.mpf(x))
    terms = [mpmath.mpf(c) * mpmath.cos(k * angle) for k, c in enumerate(coefficients)]
    return mpmath.fsum(terms), mpmath.fsum(abs(mpmath.mpf(c)) for c in coefficients)


type Exact = Callable[[float], tuple[mpmath.mpf, mpmath.mpf]]


def _held(got: np.ndarray, x: np.ndarray, exact: Exact, units: float, label: str) -> None:
    """Each result within `units` units of the last place of its sum of absolute terms."""
    epsilon = float(ml_dtypes.finfo(got.dtype).eps)
    with mpmath.workdps(40):
        for value, point in zip(got, x, strict=True):
            want, scale = exact(float(point))
            assert abs(mpmath.mpf(float(value)) - want) <= units * epsilon * scale, (label, float(point), float(value))


@pytest.mark.parametrize("label", FLOATS)
def test_a_polynomial_and_a_chebyshev_series_match_their_sums_on_every_device(label: str) -> None:
    x = _sample(FLOATS[label])
    for device in krn.devices():
        if label == "f64" and device.target.no_float64:
            continue
        out = np.zeros(x.size, FLOATS[label])
        powers[device](x, out, launch=Items(x.size))
        _held(out, x, _exact_powers, 2 * len(POWERS), f"polyval {label} on {device.target.arch}")
        series[device](x, out, launch=Items(x.size))
        exact = partial(_exact_series, coefficients=CHEBYSHEV)
        _held(out, x, exact, 4 * len(CHEBYSHEV), f"chebval {label} on {device.target.arch}")


def test_a_series_of_an_expression_reads_the_expression_once_and_matches_its_sum() -> None:
    x = (_sample(np.float32) + np.float32(1.0)) / np.float32(2.0)
    for device in krn.devices():
        out = np.zeros(x.size, np.float32)
        series_of_an_expression[device](x, out, launch=Items(x.size))
        mapped = np.float32(2.0) * x - np.float32(1.0)
        _held(out, mapped, partial(_exact_series, coefficients=(0.25, -0.5, 0.125)), 12, f"on {device.target.arch}")


def test_coefficients_that_are_no_tuple_of_two_or_more_at_the_call_are_refused_by_name() -> None:
    x = np.zeros(4, np.float32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match="tuple of 2 or more written at the call"):
            one_coefficient[device](x, np.zeros(4, np.float32), launch=Items(4))
        with pytest.raises(CaptureError, match="tuple of 2 or more written at the call"):
            named_coefficients[device](x, np.zeros(4, np.float32), launch=Items(4))
