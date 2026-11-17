"""Capture-time integer division and shifts on every device `krn.devices()` lists. A constant `//` and `%` fold with
Python's floor semantics, signed `//` and `%` on parameters agree with Python's integers, and a constant failure is the
capture error of the Python exception class it names: `1 // 0` is a `ZeroDivisionError`, `1 << -1` a `ValueError`."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError, ConstantShiftError, ConstantZeroDivisionError


@kernel
def floor_mod(out: Vector[T.i32]) -> None:
    for _ in items(out.shape[0]):
        out[0] = -7 // 3
        out[1] = -7 % 3


@kernel
def divide_by_zero(out: Vector[T.i32]) -> None:
    for _ in items(out.shape[0]):
        out[0] = 1 // 0


@kernel
def shift_by_negative(out: Vector[T.i32]) -> None:
    for _ in items(out.shape[0]):
        out[0] = 1 << -1


@kernel
def floor_divide(x: Vector[T.i32], y: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i] // y[i]


@kernel
def remainder(x: Vector[T.i32], y: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i] % y[i]


@kernel
def split(x: Vector[T.i32], quotient: Vector[T.i32], rest: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        q, r = divmod(x[i], 3)
        quotient[i] = q
        rest[i] = r


def test_constant_floor_division_and_remainder_fold_with_python_semantics_on_every_device() -> None:
    for device in krn.devices():
        out = krn.zeros(2, dtype=T.i32, device=device)
        floor_mod[device](out, launch=Items(2))
        np.testing.assert_array_equal(out.numpy(), [(-7) // 3, (-7) % 3])


def test_signed_floor_division_and_remainder_of_parameters_match_python_on_every_device() -> None:
    x, y = [-7, 7, -8, 9], [3, -2, 3, -4]
    for device in krn.devices():
        quotient, rest = krn.zeros(4, dtype=T.i32, device=device), krn.zeros(4, dtype=T.i32, device=device)
        floor_divide[device](
            krn.tensor(np.array(x, np.int32), device=device),
            krn.tensor(np.array(y, np.int32), device=device),
            quotient,
            launch=Items(4),
        )
        remainder[device](
            krn.tensor(np.array(x, np.int32), device=device),
            krn.tensor(np.array(y, np.int32), device=device),
            rest,
            launch=Items(4),
        )
        np.testing.assert_array_equal(quotient.numpy(), [a // b for a, b in zip(x, y, strict=True)])
        np.testing.assert_array_equal(rest.numpy(), [a % b for a, b in zip(x, y, strict=True)])


def test_divmod_of_a_parameter_returns_the_floor_quotient_and_remainder_on_every_device() -> None:
    x = [-7, 7, -8, 9]
    for device in krn.devices():
        quotient, rest = krn.zeros(4, dtype=T.i32, device=device), krn.zeros(4, dtype=T.i32, device=device)
        split[device](krn.tensor(np.array(x, np.int32), device=device), quotient, rest, launch=Items(4))
        assert [divmod(a, 3) for a in x] == list(zip(quotient.numpy().tolist(), rest.numpy().tolist(), strict=True))


def test_a_constant_division_by_zero_or_negative_shift_is_a_capture_error_of_the_python_class_on_every_device() -> None:
    for device in krn.devices():
        out = krn.zeros(1, dtype=T.i32, device=device)
        with pytest.raises(ZeroDivisionError) as refused:
            divide_by_zero[device](out, launch=Items(1))
        assert type(refused.value) is ConstantZeroDivisionError
        assert isinstance(refused.value, CaptureError)
        with pytest.raises(ValueError) as shifted:
            shift_by_negative[device](out, launch=Items(1))
        assert type(shifted.value) is ConstantShiftError
        assert isinstance(shifted.value, CaptureError)
