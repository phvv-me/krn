"""The elementary functions of a fraction return a fraction of its type, on every device.

`exp`, `log`, `sqrt`, `sin` and `tanh` of a fraction give a fraction: the float value of the function on the largest
power-of-two denominator that keeps the numerator in its type (owner, 2026-11-20: a function returns its input
type, by the cheap approximation for now). So a result is held within one step of that denominator beside the
gate of `krn.math`, 1 per cent of the value, against mpmath's function of the exact fraction. A value past the
numerators of the type raises OverflowError. A fraction of 64-bit parts computes in float64, and a device with
none refuses it by name."""

from fractions import Fraction

import mpmath
import numpy as np
import pytest

import krn
from krn import Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature

from ..helpers import elementary

EXACT = {"exp": mpmath.exp, "log": mpmath.log, "sqrt": mpmath.sqrt, "sin": mpmath.sin, "tanh": mpmath.tanh}
GATE = 0.01  # the relative error a result of krn.math may have
NO_FLOAT64 = "f64 is not available on"


@kernel
def exp_each[X: T.Q](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp(x[i])


@kernel
def log_each[X: T.Q](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log(x[i])


@kernel
def sqrt_each[X: T.Q](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


@kernel
def sin_each[X: T.Q](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sin(x[i])


@kernel
def tanh_each[X: T.Q](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanh(x[i])


EACH = {"exp": exp_each, "log": log_each, "sqrt": sqrt_each, "sin": sin_each, "tanh": tanh_each}


def wanted(name: str, value: Fraction, bits: int) -> mpmath.mpf | None:
    """The exact function of a fraction, or None where it is no real number or is past the numerators of the type."""
    if (name == "log" and value <= 0) or (name == "sqrt" and value < 0) or (name == "exp" and value > bits):
        return None
    with mpmath.workdps(40):
        exact = EXACT[name](mpmath.mpf(value.numerator) / value.denominator)
    return exact if abs(exact) < 2 ** (bits - 1) - 1 else None


def step(exact: mpmath.mpf, bits: int) -> float:
    """The spacing of the power-of-two denominator a value of this size takes in a fraction of `bits`-bit parts."""
    whole = max(int(mpmath.floor(mpmath.log(abs(exact), 2))), 0) if exact else 0
    return 2.0 ** -(bits - 2 - whole)


@pytest.mark.parametrize("part", elementary.FRACTION_OF)
def test_a_function_of_a_fraction_is_a_fraction_within_a_step_of_its_value_on_every_device(
    part: type[np.integer],
) -> None:
    bits = np.iinfo(part).bits
    drawn = elementary.fractions(part, 5)
    values = [Fraction(int(num), int(den)) for num, den in zip(drawn["num"], drawn["den"], strict=True)]
    for name, route in EACH.items():
        exact = [wanted(name, value, bits) for value in values]
        held = np.array([found is not None for found in exact])
        x = drawn[held]
        for device in krn.devices():
            out = np.zeros_like(x)
            if bits == 64 and not device.target.has(Feature.FLOAT64):
                with pytest.raises(TargetError, match=NO_FLOAT64):
                    route[device](x, out)
                continue
            route[device](x, out)
            assert (out["den"] > 0).all(), (device.target.arch, name)
            for num, den, want in zip(
                out["num"], out["den"], (found for found in exact if found is not None), strict=True
            ):
                off = abs(mpmath.mpf(int(num)) / int(den) - want)
                assert off <= GATE * abs(want) + step(want, bits), (device.target.arch, name, part.__name__, num, den)


def test_a_value_past_the_numerators_of_a_fraction_raises_on_every_device() -> None:
    x = np.zeros(3, np.dtype([("num", np.int8), ("den", np.uint8)]))
    x["num"], x["den"] = [1, 99, 1], [1, 1, 2]
    for device in krn.devices():
        with pytest.raises(OverflowError):
            exp_each[device](x, np.zeros_like(x))
