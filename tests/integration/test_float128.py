import mpmath
import numpy as np
import pytest

import krn
from krn import Feature, Matrix, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

from ..helpers import quad

EXACT = {"exp": mpmath.exp, "log": mpmath.log, "sqrt": mpmath.sqrt, "sin": mpmath.sin, "tanh": mpmath.tanh}
REFUSED = "f128 is not available on"


@kernel
def five(x: Vector[T.f128], out: Matrix[T.f128]) -> None:
    for i in items(x):
        out[0, i] = math.exp(x[i])
        out[1, i] = math.log(x[i])
        out[2, i] = math.sqrt(x[i])
        out[3, i] = math.sin(x[i])
        out[4, i] = math.tanh(x[i])


@kernel
def four(x: Vector[T.f128], y: Vector[T.f128], out: Matrix[T.f128]) -> None:
    for i in items(x):
        out[0, i] = x[i] + y[i]
        out[1, i] = x[i] - y[i]
        out[2, i] = x[i] * y[i]
        out[3, i] = x[i] / y[i]


@kernel
def widened(x: Vector[T.f64], wide: Vector[T.f128], back: Vector[T.f64]) -> None:
    for i in items(x):
        wide[i] = x[i].to(T.f128) * 1.0
        back[i] = wide[i].to(T.f64)


def drawn(seed: int, count: int) -> list[mpmath.mpf]:
    """Seeded values in [0.1, 6] with digits past a float64's: a float64 plus another 60 binary places below it."""
    rng = np.random.default_rng(seed)
    heads, tails = rng.uniform(0.1, 6.0, count), rng.uniform(0.0, 1.0, count)
    with mpmath.workprec(quad.PRECISION):
        return [
            mpmath.mpf(float(head)) + mpmath.mpf(float(tail)) * mpmath.mpf(2) ** -60
            for head, tail in zip(heads, tails, strict=True)
        ]


def test_the_5_functions_of_an_f128_are_within_a_place_of_mpmath_or_refused_by_name_on_every_device() -> None:
    x = quad.packed(drawn(5, 256))
    held = quad.unpacked(x)
    for device in krn.devices():
        with device:
            out = np.zeros((5, x.size), quad.QUAD)
            if not device.target.has(Feature.FLOAT128):
                with pytest.raises(TargetError, match=REFUSED):
                    five(x, out)
                continue
            five(x, out)
            with mpmath.workprec(quad.PRECISION):
                for row, (name, exact) in zip(out, EXACT.items(), strict=True):
                    worst = max(
                        quad.places(got, exact(value)) for got, value in zip(quad.unpacked(row), held, strict=True)
                    )
                    assert worst <= 1.0, (device.target.arch, name, worst)


def test_the_arithmetic_of_an_f128_rounds_the_exact_result_once_or_is_refused_by_name_on_every_device() -> None:
    x, y = quad.packed(drawn(7, 256)), quad.packed(drawn(11, 256))
    a, b = quad.unpacked(x), quad.unpacked(y)
    with mpmath.workprec(quad.PRECISION):
        exact = [[p + q for p, q in zip(a, b, strict=True)], [p - q for p, q in zip(a, b, strict=True)]]
        exact += [[p * q for p, q in zip(a, b, strict=True)], [p / q for p, q in zip(a, b, strict=True)]]
    wanted = [quad.packed(row) for row in exact]
    for device in krn.devices():
        with device:
            out = np.zeros((4, x.size), quad.QUAD)
            if not device.target.has(Feature.FLOAT128):
                with pytest.raises(TargetError, match=REFUSED):
                    four(x, y, out)
                continue
            four(x, y, out)
            for row, want, sign in zip(out, wanted, "+-*/", strict=True):
                assert np.array_equal(row, want), (device.target.arch, sign)


def test_a_float64_widens_to_an_f128_and_back_as_itself_or_is_refused_by_name_on_every_device() -> None:
    x = np.random.default_rng(13).uniform(-9.0, 9.0, 256)
    for device in krn.devices():
        with device:
            wide, back = np.zeros(x.size, quad.QUAD), np.zeros_like(x)
            if not device.target.has(Feature.FLOAT128):
                with pytest.raises(TargetError, match=f"{REFUSED}|f64 is not available on"):
                    widened(x, wide, back)
                continue
            widened(x, wide, back)
            with mpmath.workprec(quad.PRECISION):
                assert quad.unpacked(wide) == [mpmath.mpf(float(value)) for value in x], device.target.arch
            assert np.array_equal(back, x), device.target.arch
