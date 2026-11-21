"""A function of a kernel returns from the arms of `if` statements, as Python does: the statements after an `if`
that returns run only where it did not.
Held on every device `krn.devices()` lists against NumPy. A `return` inside a loop stays refused by name."""

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError


@kernel
def size[F: T.fp](x: F) -> F:
    if x != x:
        return x
    if x < 0.0:
        return -x
    return x


@kernel
def capped[F: T.fp](x: F) -> F:
    if x > 1.0:
        return x - 1.0
    twice = x * 2.0
    if twice > 1.0:
        return twice - 1.0
    return twice


@kernel
def each[F: T.fp](x: Vector[F], sizes: Vector[F], caps: Vector[F]) -> None:
    for i in items(x.shape[0]):
        sizes[i] = size(x[i])
        caps[i] = capped(x[i])


@kernel
def first_above(x: T.f32) -> T.f32:
    for k in range(3):
        if x > k:
            return x
    return -x


@kernel
def looped(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = first_above(x[i])


def test_a_function_returns_from_the_arms_of_its_ifs_on_every_device() -> None:
    x = np.array([1.5, -2.0, np.inf, -np.inf, np.nan, 0.25, 0.75, -0.0, 1.0], np.float32)
    twice = x * np.float32(2.0)
    with np.errstate(invalid="ignore"):
        caps = np.where(x > 1.0, x - np.float32(1.0), np.where(twice > 1.0, twice - np.float32(1.0), twice))
    for device in krn.devices():
        sizes, got = np.zeros_like(x), np.zeros_like(x)
        each[device](x, sizes, got)
        np.testing.assert_array_equal(sizes, np.abs(x), err_msg=device.target.arch)
        np.testing.assert_array_equal(got, caps, err_msg=device.target.arch)


def test_a_return_inside_a_loop_is_refused_by_name_on_every_device() -> None:
    x = np.ones(4, np.float32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match="`return` must be the last statement"):
            looped[device](x, np.zeros_like(x))
