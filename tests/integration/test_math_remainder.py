"""remainder and remquo on every device `krn.devices()` lists, against exact references: Python's math.remainder for
the IEEE remainder, and the quotient from fractions.Fraction rounded half to even. Both are exact operations, so the
comparison is bit for bit (signed zeros included). The samples are seeded random pairs over a wide range of
magnitudes, exact half-way cases (x = (k + 1/2) y), huge quotients and the special values. Float32 runs everywhere;
float64 runs where the target has FLOAT64, and a target without it refuses the name by name, which the test asserts."""

import math as pymath
from fractions import Fraction

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.types.numbers.floating import fp


@kernel
def remainder_each[F: fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.remainder(x[i], y[i])


@kernel
def remquo_each[F: fp](x: Vector[F], y: Vector[F], out: Vector[F], quo: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        step = math.remquo(x[i], y[i])
        out[i] = step[0]
        quo[i] = step[1]


def dtypes(device) -> tuple[type[np.floating], ...]:
    return (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)


def invalid(x: float, y: float) -> bool:
    return pymath.isnan(x) or pymath.isnan(y) or pymath.isinf(x) or y == 0.0


def remainder_reference(x: float, y: float) -> float:
    if invalid(x, y):
        return np.nan
    if pymath.isinf(y):
        return x
    return pymath.remainder(x, y)


def quotient_reference(x: float, y: float) -> int:
    if invalid(x, y) or pymath.isinf(y):
        return 0
    n = round(Fraction(x) / Fraction(y))
    sign = -1 if (x < 0) != (y < 0) else 1
    return sign * (abs(n) % 8)


def samples(rng: np.random.Generator, dtype: type[np.floating]) -> tuple[np.ndarray, np.ndarray]:
    count = 1500
    magnitude_x = np.exp(rng.uniform(-20.0, 20.0, count))
    magnitude_y = np.exp(rng.uniform(-20.0, 20.0, count))
    xs = rng.choice([-1.0, 1.0], count) * magnitude_x
    ys = rng.choice([-1.0, 1.0], count) * magnitude_y
    halves = np.array([0.5, 1.0, 3.0, 0.75, 2.0, 0.125], np.float64)
    ties_y = np.repeat(halves, 40) * rng.choice([-1.0, 1.0], 240)
    ties_k = np.tile(np.arange(-20, 20) + 0.5, 6)
    ties_x = ties_k * ties_y
    specials = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 2.0, 3.0, 1e30, 3e-5, 3.0 * 2.0**-14])
    special_x = np.repeat(specials, specials.size)
    special_y = np.tile(specials, specials.size)
    x = np.concatenate([xs, ties_x, special_x, [2.0**100, -(2.0**-100) * 3.0]])
    y = np.concatenate([ys, ties_y, special_y, [3e-30, 7.0]])
    return x.astype(dtype), y.astype(dtype)


def assert_bits_equal(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    assert np.array_equal(np.isnan(actual), np.isnan(expected)), (label, "NaN placement")
    finite = ~np.isnan(expected)
    assert np.array_equal(
        actual[finite].view(np.uint64 if actual.dtype == np.float64 else np.uint32),
        expected[finite].view(np.uint64 if actual.dtype == np.float64 else np.uint32),
    ), (label, "bits")


def test_remainder_matches_the_ieee_remainder_on_every_device() -> None:
    rng = np.random.default_rng(801)
    for device in krn.devices():
        for dtype in dtypes(device):
            x, y = samples(rng, dtype)
            want = np.array(
                [remainder_reference(float(a), float(b)) for a, b in zip(x, y, strict=True)], np.float64
            ).astype(dtype)
            out = np.zeros_like(x)
            remainder_each[device](x, y, out, launch=Items(x.size))
            assert_bits_equal(out, want, f"remainder {dtype.__name__}")


def test_remquo_matches_the_rounded_quotient_on_every_device() -> None:
    rng = np.random.default_rng(802)
    for device in krn.devices():
        for dtype in dtypes(device):
            x, y = samples(rng, dtype)
            want_r = np.array(
                [remainder_reference(float(a), float(b)) for a, b in zip(x, y, strict=True)], np.float64
            ).astype(dtype)
            want_q = np.array([quotient_reference(float(a), float(b)) for a, b in zip(x, y, strict=True)], np.int32)
            out = np.zeros_like(x)
            quo = np.zeros(x.size, np.int32)
            remquo_each[device](x, y, out, quo, launch=Items(x.size))
            assert_bits_equal(out, want_r, f"remquo remainder {dtype.__name__}")
            assert np.array_equal(quo, want_q), ("remquo quotient", dtype.__name__, device)


def test_float64_is_refused_by_name_where_the_target_lacks_it() -> None:
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            continue
        with pytest.raises(TargetError) as refused:
            remainder_each[device](np.full(4, 0.5, np.float64), np.full(4, 0.5, np.float64), np.zeros(4, np.float64))
        assert "f64" in str(refused.value) and "Instead:" in str(refused.value), str(refused.value)
