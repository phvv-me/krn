"""The scalar surface of basic math on every device `krn.devices()` lists. A comparison with NaN is false except
`!=`, and signed zeros compare equal. A division by zero gives inf or NaN, and a conversion to int truncates toward
zero. A domain error (sqrt or log of a negative, log of zero) returns NaN or -inf and raises nothing. The references
are NumPy's float32 results. The refusals are covered by test_math_exponent_rounding.py (float64 by name) and
test_integer_division_refusals.py (integer division by zero and minimum divided by -1)."""

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import math as kmath
from krn import types as T


@kernel
def compare(x: Vector[T.f32], y: Vector[T.f32], eq: Vector[T.f32], lt: Vector[T.f32], ne: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        eq[i] = kmath.where(x[i] == y[i], 1.0, 0.0)
        lt[i] = kmath.where(x[i] < y[i], 1.0, 0.0)
        ne[i] = kmath.where(x[i] != y[i], 1.0, 0.0)


@kernel
def divide(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] / y[i]


@kernel
def truncate(x: Vector[T.f32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.i32)


@kernel
def root(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.sqrt(x[i])


@kernel
def logarithm(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.log(x[i])


def test_comparisons_division_and_truncating_conversions_follow_ieee_on_every_device() -> None:
    a = np.array([np.nan, 1.0, 1.0, -0.0, 0.0, 1.0], np.float32)
    b = np.array([np.nan, 2.0, 1.0, 0.0, -0.0, np.nan], np.float32)
    numerator = np.array([1.0, 0.0, -1.0, 2.0, 1.0, 0.0], np.float32)
    denominator = np.array([0.0, 0.0, 0.0, 0.5, -0.0, np.nan], np.float32)
    values = np.array([-2.7, 2.7, 0.5, -0.5, 1e6, -1e6], np.float32)
    for device in krn.devices():
        eq, lt, ne = (np.zeros(a.size, np.float32) for _ in range(3))
        compare[device](a, b, eq, lt, ne)
        np.testing.assert_array_equal(eq, (a == b).astype(np.float32), err_msg=str(device.target.arch))
        np.testing.assert_array_equal(lt, (a < b).astype(np.float32), err_msg=str(device.target.arch))
        np.testing.assert_array_equal(ne, (a != b).astype(np.float32), err_msg=str(device.target.arch))

        out = np.zeros(a.size, np.float32)
        divide[device](numerator, denominator, out)
        with np.errstate(divide="ignore", invalid="ignore"):
            want = numerator / denominator
        np.testing.assert_allclose(out, want, rtol=2**-22, equal_nan=True, err_msg=str(device.target.arch))

        out = np.zeros(values.size, np.int32)
        truncate[device](values, out)
        np.testing.assert_array_equal(out, np.trunc(values).astype(np.int32), err_msg=str(device.target.arch))


def test_domain_errors_return_nan_or_negative_infinity_and_never_raise_on_every_device() -> None:
    x = np.array([-1.0, 0.0, 4.0, np.inf, np.nan], np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        want_root, want_log = np.sqrt(x), np.log(x)
    for device in krn.devices():
        out = np.zeros(x.size, np.float32)
        root[device](x, out)
        np.testing.assert_allclose(out, want_root, rtol=2**-22, equal_nan=True, err_msg=str(device.target.arch))

        out = np.zeros(x.size, np.float32)
        logarithm[device](x, out)
        np.testing.assert_allclose(out, want_log, rtol=2**-21, equal_nan=True, err_msg=str(device.target.arch))
