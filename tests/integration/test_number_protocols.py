"""Device numbers on the host and in a kernel, on every device `krn.devices()` lists.

A device box registers with the `numbers` ABCs without inheriting from `int`, compares by value and refuses host
arithmetic by name. In a kernel, `float(...)` is refused with the conversion to use, and adding two integer types of
different widths is refused at capture, so both are checked on every device.
"""

import numbers
import re

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError


@kernel
def float_call(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x):
        y[i] = float(x[i])


@kernel
def unlike_add(x: Vector[T.u8], y: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = x[i] + y[i]


def test_device_numbers_register_with_the_numbers_abcs_and_compare_by_value() -> None:
    assert isinstance(T.u8(3), numbers.Integral)
    assert isinstance(T.f32(1.0), numbers.Real)
    assert not isinstance(T.u8(3), int)
    assert T.u8(3) == 3 and hash(T.u8(3)) == hash(3)
    assert T.is_instance(T.f32(1.0), T.f32)
    assert not T.is_instance(T.u8(3), T.f32)


def test_host_arithmetic_on_a_device_box_is_refused_by_name() -> None:
    with pytest.raises(TypeError, match=re.escape("use int(x) or float(x) for host arithmetic")):
        T.u8(3) + 4


def test_float_in_a_kernel_is_refused_and_the_conversion_is_named_on_every_device() -> None:
    x = np.array([1.0, 2.0], np.float32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=re.escape("`T.f32(x)` or `x.to(T.f32)`")):
            float_call[device](x, np.zeros(2, np.float32), launch=Items(2))


def test_adding_unlike_integer_types_in_a_kernel_is_refused_at_capture_on_every_device() -> None:
    x, y = np.ones(2, np.uint8), np.ones(2, np.uint32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=re.escape("dtype mismatch in `+`: u8 and u32; convert one side")):
            unlike_add[device](x, y, np.zeros(2, np.uint32), launch=Items(2))
