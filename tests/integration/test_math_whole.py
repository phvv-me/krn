"""The elementary functions of an integer return an integer of its type, on every device.

`exp`, `log`, `sqrt`, `sin` and `tanh` of an integer give the exact value rounded to the nearest integer of the type
of the operand (owner, 2026-11-20: a function returns its input type). The reference is mpmath's value at 60 digits,
rounded once: every value of an 8-bit type, and the ends of the range, values near zero and drawn values of a wider
one. A result the type does not hold raises, since an integer has no infinity and no NaN: OverflowError for a value
past the range (e**22 in an `i32`, the logarithm of 0, a sine of -1 in an unsigned type) and ValueError where the
real function has no value (a logarithm or a root of an integer below zero)."""

import mpmath
import numpy as np
import pytest

import krn
from krn import Vector, items, kernel, math
from krn import types as T

EXACT = {"exp": mpmath.exp, "log": mpmath.log, "sqrt": mpmath.sqrt, "sin": mpmath.sin, "tanh": mpmath.tanh}
KINDS = (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64)
PAST_EVERY_TYPE = 60  # e**60 is past a u64, and mpmath is not asked for the integer e**(2**63) is


@kernel
def exp_each[I: T.Z](x: Vector[I], out: Vector[I]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp(x[i])


@kernel
def log_each[I: T.Z](x: Vector[I], out: Vector[I]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log(x[i])


@kernel
def sqrt_each[I: T.Z](x: Vector[I], out: Vector[I]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


@kernel
def sin_each[I: T.Z](x: Vector[I], out: Vector[I]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sin(x[i])


@kernel
def tanh_each[I: T.Z](x: Vector[I], out: Vector[I]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanh(x[i])


EACH = {"exp": exp_each, "log": log_each, "sqrt": sqrt_each, "sin": sin_each, "tanh": tanh_each}


def nearest(name: str, value: int, kind: type[np.integer]) -> int | None:
    """The exact value of `name` at `value` rounded to the nearest integer, or None where `kind` does not hold it."""
    if (
        (name == "exp" and value > PAST_EVERY_TYPE)
        or (name in ("log", "sqrt") and value < 0)
        or (name, value) == ("log", 0)
    ):
        return None
    with mpmath.workdps(60):
        whole = int(mpmath.nint(EXACT[name](mpmath.mpf(value))))
    return whole if np.iinfo(kind).min <= whole <= np.iinfo(kind).max else None


def operands(kind: type[np.integer]) -> np.ndarray:
    """Every value of an 8-bit type; of a wider one its ends, the values near zero and seeded draws. Shape (n,)."""
    info = np.iinfo(kind)
    if info.bits == 8:
        return np.arange(info.min, info.max + 1).astype(kind)
    rng = np.random.default_rng(3)
    spread = [int(value) for value in rng.integers(info.min, info.max, 300, dtype=kind, endpoint=True)]
    near = range(max(info.min, -60), 61)
    return np.array(sorted({info.min, info.min + 1, info.max - 1, info.max, *spread, *near}), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_a_function_of_an_integer_is_the_exact_value_rounded_to_its_type_on_every_device(
    kind: type[np.integer],
) -> None:
    values = operands(kind)
    for name, route in EACH.items():
        wants = [nearest(name, int(value), kind) for value in values]
        held = np.array([want is not None for want in wants])
        x, want = values[held], np.array([want for want in wants if want is not None], kind)
        for device in krn.devices():
            out = np.zeros_like(x)
            route[device](x, out)
            wrong = np.flatnonzero(out != want)
            assert wrong.size == 0, (device.target.arch, name, kind.__name__, x[wrong[:3]], out[wrong[:3]])


@pytest.mark.parametrize(
    ("name", "kind", "value", "raised"),
    [
        ("exp", np.int32, 22, OverflowError),
        ("exp", np.uint8, 6, OverflowError),
        ("log", np.int32, 0, OverflowError),
        ("log", np.int16, -3, ValueError),
        ("sqrt", np.int64, -4, ValueError),
        ("sin", np.uint8, 4, OverflowError),
    ],
)
def test_a_result_the_integer_type_does_not_hold_raises_by_its_kind_on_every_device(
    name: str, kind: type[np.integer], value: int, raised: type[Exception]
) -> None:
    x = np.array([1, value, 1], kind)
    for device in krn.devices():
        with pytest.raises(raised):
            EACH[name][device](x, np.zeros_like(x))
