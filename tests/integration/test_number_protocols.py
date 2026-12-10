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


@kernel
def signed_add(x: Vector[T.i32], y: Vector[T.u32], out: Vector[T.u32]) -> None:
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
        with device, pytest.raises(CaptureError, match=re.escape("`T.f32(x)` or `x.to(T.f32)`")):
            float_call(x, np.zeros(2, np.float32), launch=Items(2))


def test_a_narrower_integer_widens_and_a_signedness_mix_is_refused_at_capture_on_every_device() -> None:
    """CONTRIBUTING rule 53: u8 + u32 adds in u32, which holds every u8; i32 + u32 can change a value, so it is
    refused with the conversion to write."""
    x, y = np.array([200, 255], np.uint8), np.array([100, 0xFFFFFFFF], np.uint32)
    for device in krn.devices():
        with device:
            out = np.zeros(2, np.uint32)
            unlike_add(x, y, out, launch=Items(2))
            np.testing.assert_array_equal(out, (x.astype(np.uint64) + y) % (1 << 32), err_msg=str(device))
            with pytest.raises(CaptureError, match=re.escape("dtype mismatch in `+`: i32 and u32; convert one side")):
                signed_add(x.astype(np.int32), y, np.zeros(2, np.uint32), launch=Items(2))


@kernel
def narrow_product_first(x: Vector[T.u8], y: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        value = x[i] * x[i] + y[i]
        out[i] = value


@kernel
def narrow_product_last(x: Vector[T.u8], y: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        value = y[i] + x[i] * x[i]
        out[i] = value


def test_a_narrow_product_widens_to_its_wide_operand_on_either_side_on_every_device() -> None:
    """CONTRIBUTING rule 53: the byte product is as wide as the u32 it meets, whichever side it is on."""
    x, y = np.full(3, 16, np.uint8), np.zeros(3, np.uint32)
    for device in krn.devices():
        with device:
            for run in (narrow_product_first, narrow_product_last):
                out = np.zeros(3, np.uint32)
                run(x, y, out)
                np.testing.assert_array_equal(out, [256, 256, 256], err_msg=f"{run.name} on {device}")


@kernel
def negated_where(flag, x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = -x[i] if flag else x[i]


def test_a_python_or_numpy_bool_folds_into_the_kernel_and_is_passed_as_nothing_on_every_device() -> None:
    """A bool keys its own specialization, so the Apple GPU, which takes no one-byte argument, runs it."""
    x = np.arange(1, 5, dtype=np.float32)
    for device in krn.devices():
        with device:
            for flag, want in ((True, -x), (np.True_, -x), (False, x), (np.False_, x)):
                out = np.zeros_like(x)
                negated_where(flag, x, out)
                np.testing.assert_array_equal(out, want, err_msg=f"{flag!r} on {device}")
