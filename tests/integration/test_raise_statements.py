"""`raise` inside a kernel on every device `krn.devices()` lists.

A raise in each failing lane arrives as one group with its count, and the lanes that did not fail keep their writes. A
single failing lane arrives bare, with the kernel note. The forms a device cannot carry are refused at capture with the
rule that names them: a whole tensor as the argument, a host control-flow class, a bare `raise` outside a handler, and a
dotted class name.
"""

import builtins
import re

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError, KernelErrorGroup


@kernel
def reciprocal_checked(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        if x[i] == 0.0:
            raise ValueError(f"zero at {i}")
        out[i] = 1.0 / x[i]


@kernel
def raise_vector(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    raise ValueError(x)


@kernel
def raise_interrupt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    raise KeyboardInterrupt()


@kernel
def bare_outside(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    raise


@kernel
def dotted_class(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    raise builtins.ValueError("x")


def test_several_raises_arrive_as_one_group_and_the_other_lanes_keep_their_writes_on_every_device() -> None:
    x = np.array([1.0, 0.0, 2.0, 0.0], np.float32)
    for device in krn.devices():
        out = krn.zeros(4, dtype=T.f32, device=device)
        with pytest.raises(KernelErrorGroup) as caught:
            reciprocal_checked[device](krn.tensor(x, device=device), out, launch=Items(4))
            device.sync()
        assert caught.value.total_observed == 2
        assert sorted(str(member) for member in caught.value.exceptions) == ["zero at 1", "zero at 3"]
        np.testing.assert_array_equal(out.numpy(), [1.0, 0.0, 0.5, 0.0], err_msg=device.target.arch)


def test_a_single_raise_arrives_bare_with_its_kernel_note_and_keeps_the_other_lanes_on_every_device() -> None:
    x = np.array([1.0, 0.0, 2.0, 3.0], np.float32)
    for device in krn.devices():
        out = krn.zeros(4, dtype=T.f32, device=device)
        with pytest.raises(ValueError) as caught:
            reciprocal_checked[device](krn.tensor(x, device=device), out, launch=Items(4))
            device.sync()
        assert str(caught.value) == "zero at 1"
        assert any("reciprocal_checked" in note for note in caught.value.__notes__), device.target.arch
        want = np.array([1.0, 0.0, 0.5, np.float32(1.0) / np.float32(3.0)], np.float32)
        np.testing.assert_array_equal(out.numpy(), want, err_msg=device.target.arch)


@pytest.mark.parametrize(
    ("kernel_fn", "reason"),
    [
        (raise_vector, "`x` cannot be a raise argument; a raise passes positional arguments only"),
        (raise_interrupt, "KeyboardInterrupt is refused as host control flow"),
        (bare_outside, "no active exception to re-raise: a bare `raise` must be inside an `except` handler"),
        (dotted_class, "`builtins.ValueError` is not a class name; import the class by name"),
    ],
)
def test_a_raise_form_a_device_cannot_carry_is_refused_at_capture_by_name_on_every_device(
    kernel_fn, reason: str
) -> None:
    x = np.ones(2, np.float32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=re.escape(reason)):
            kernel_fn[device](krn.tensor(x, device=device), krn.zeros(2, dtype=T.f32, device=device), launch=Items(2))
