"""Infinite and NaN constants in a kernel on every device `krn.devices()` lists: `krn.math.inf` seeds a running maximum,
a row of minus infinities keeps minus infinity, adding `krn.math.inf` gives infinity, `krn.math.nan` is unequal to
itself, and a `Const[float]` field defaults to minus infinity. The Python spelling `float("inf")` is refused with the
spelling that works. The reference is NumPy over the same float32 values."""

import numpy as np
import pytest

import krn
from krn import Const, T, Vector, items, kernel
from krn import math as kmath
from krn.errors import CaptureError


@kernel
def running_max(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(1):
        m = T.f32(-kmath.inf)
        for j in range(x.shape[0]):
            m = max(m, x[j])
        out[i] = m


@kernel
def plus_infinity(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + kmath.inf


@kernel
def nan_is_unequal(out: Vector[T.f32]) -> None:
    for i in items(1):
        n = T.f32(kmath.nan)
        out[i] = T.f32(1.0) if n != n else T.f32(0.0)


@krn.struct
class Floor:
    low: Const[float] = -kmath.inf
    scale: T.f32 = T.f32(1.0)


@kernel
def floor_low(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    floor = Floor()
    for i in items(x.shape[0]):
        out[i] = max(floor.low, x[i]) * floor.scale


@kernel
def python_float_inf(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = float("inf")


def test_infinite_constants_match_numpy_on_every_device() -> None:
    x = np.array([3, 1, 2], dtype=np.float32)
    for device in krn.devices():
        out = np.zeros(1, np.float32)
        running_max[device](x, out)
        np.testing.assert_array_equal(out, np.float32(3.0)[None], err_msg=str(device.target.arch))

        out = np.zeros(1, np.float32)
        running_max[device](np.full(3, -np.inf, np.float32), out)
        np.testing.assert_array_equal(out, np.array([-np.inf], np.float32), err_msg=str(device.target.arch))

        out = np.zeros(3, np.float32)
        plus_infinity[device](x, out)
        np.testing.assert_array_equal(out, np.full(3, np.inf, np.float32), err_msg=str(device.target.arch))

        out = np.zeros(1, np.float32)
        nan_is_unequal[device](out)
        np.testing.assert_array_equal(out, np.ones(1, np.float32), err_msg=str(device.target.arch))

        signed = np.array([-3, 1, -2], dtype=np.float32)
        out = np.zeros(3, np.float32)
        floor_low[device](signed, out)
        np.testing.assert_array_equal(out, signed, err_msg=str(device.target.arch))


def test_python_float_inf_is_refused_with_the_krn_spelling() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"use `krn\.math\.inf` and `krn\.math\.nan`"):
            python_float_inf[device](np.zeros(3, np.float32), np.zeros(3, np.float32))
