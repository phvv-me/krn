"""f128, the binary128 float, on every device.

A device that computes it, an NVIDIA device of compute capability 10.0 or later, holds `exp`, `log`, `sqrt`, `sin`
and `tanh` of an f128 within one unit of the last place of mpmath's value at 400 bits: they are NVIDIA's FP128
functions, linked into the kernel, and 0.53 is the most measured on an RTX 5080. Each of `+ - * /` is the exact
result rounded once, and a float64 widened to f128 and narrowed back is itself. Every other device refuses an f128
value by name. NumPy has no binary128, so an f128 array is a record of the 2 words of 64 bits of each value
(tests/helpers/quad.py)."""

import mpmath
import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature

from ..helpers import quad

EXACT = {"exp": mpmath.exp, "log": mpmath.log, "sqrt": mpmath.sqrt, "sin": mpmath.sin, "tanh": mpmath.tanh}
REFUSED = "f128 is not available on"


@kernel
def five(x: Vector[T.f128], out: Matrix[T.f128]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = math.exp(x[i])
        out[1, i] = math.log(x[i])
        out[2, i] = math.sqrt(x[i])
        out[3, i] = math.sin(x[i])
        out[4, i] = math.tanh(x[i])


@kernel
def four(x: Vector[T.f128], y: Vector[T.f128], out: Matrix[T.f128]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = x[i] + y[i]
        out[1, i] = x[i] - y[i]
        out[2, i] = x[i] * y[i]
        out[3, i] = x[i] / y[i]


@kernel
def widened(x: Vector[T.f64], wide: Vector[T.f128], back: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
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
        out = np.zeros((5, x.size), quad.QUAD)
        if not device.target.has(Feature.FLOAT128):
            with pytest.raises(TargetError, match=REFUSED):
                five[device](x, out)
            continue
        five[device](x, out)
        with mpmath.workprec(quad.PRECISION):
            for row, (name, exact) in zip(out, EXACT.items(), strict=True):
                worst = max(quad.places(got, exact(value)) for got, value in zip(quad.unpacked(row), held, strict=True))
                assert worst <= 1.0, (device.target.arch, name, worst)


def test_the_arithmetic_of_an_f128_rounds_the_exact_result_once_or_is_refused_by_name_on_every_device() -> None:
    x, y = quad.packed(drawn(7, 256)), quad.packed(drawn(11, 256))
    a, b = quad.unpacked(x), quad.unpacked(y)
    with mpmath.workprec(quad.PRECISION):
        exact = [[p + q for p, q in zip(a, b, strict=True)], [p - q for p, q in zip(a, b, strict=True)]]
        exact += [[p * q for p, q in zip(a, b, strict=True)], [p / q for p, q in zip(a, b, strict=True)]]
    wanted = [quad.packed(row) for row in exact]
    for device in krn.devices():
        out = np.zeros((4, x.size), quad.QUAD)
        if not device.target.has(Feature.FLOAT128):
            with pytest.raises(TargetError, match=REFUSED):
                four[device](x, y, out)
            continue
        four[device](x, y, out)
        for row, want, sign in zip(out, wanted, "+-*/", strict=True):
            assert np.array_equal(row, want), (device.target.arch, sign)


def test_a_float64_widens_to_an_f128_and_back_as_itself_or_is_refused_by_name_on_every_device() -> None:
    x = np.random.default_rng(13).uniform(-9.0, 9.0, 256)
    for device in krn.devices():
        wide, back = np.zeros(x.size, quad.QUAD), np.zeros_like(x)
        if not device.target.has(Feature.FLOAT128):
            with pytest.raises(TargetError, match=f"{REFUSED}|f64 is not available on"):
                widened[device](x, wide, back)
            continue
        widened[device](x, wide, back)
        with mpmath.workprec(quad.PRECISION):
            assert quad.unpacked(wide) == [mpmath.mpf(float(value)) for value in x], device.target.arch
        assert np.array_equal(back, x), device.target.arch
