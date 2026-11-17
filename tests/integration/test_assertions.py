"""`assert` inside a kernel on every device `krn.devices()` lists.

A failed `assert` raises `AssertionError` with its constant message once the launch completes; its note names the kernel
line and the failing item, and the other lanes keep their writes. An empty `max` over a range raises `ValueError` on
each lane, as Python does, and the lanes' equal failures arrive as one group counting them. A whole tensor as an assert
message is refused at capture.
"""

import re

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError, KernelErrorGroup


@kernel
def checked_assert(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        assert x[i] != 0.0, "x must not be zero"
        out[i] = 1.0 / x[i]


@kernel
def empty_fold(x: Vector[T.f32], out: Vector[T.f32], n: int) -> None:
    for i in items(x):
        out[i] = max(x[j] for j in range(n))


@kernel
def tensor_message(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        assert x[i] != 0.0, x
        out[i] = 1.0 / x[i]


X = np.array([1.0, 0.0, 2.0], np.float32)


def test_a_failed_assert_raises_its_message_with_the_failing_item_and_keeps_the_other_lanes_on_every_device() -> None:
    for device in krn.devices():
        out = krn.zeros(3, dtype=T.f32, device=device)
        with pytest.raises(AssertionError) as caught:
            checked_assert[device](krn.tensor(X, device=device), out, launch=Items(3))
            device.sync()
        assert str(caught.value) == "x must not be zero", device.target.arch
        assert any("checked_assert" in note for note in caught.value.__notes__), device.target.arch
        assert "item 1 (block 0, thread 1)" in caught.value.__notes__, device.target.arch
        expected = np.where(X != 0.0, 1.0 / np.where(X != 0.0, X, 1.0), 0.0).astype(np.float32)
        np.testing.assert_array_equal(out.numpy(), expected, err_msg=device.target.arch)


def test_max_of_an_empty_range_raises_value_error_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(KernelErrorGroup) as caught:
            empty_fold[device](
                krn.tensor(X, device=device), krn.zeros(3, dtype=T.f32, device=device), 0, launch=Items(3)
            )
            device.sync()
        assert caught.value.total_observed == 3 and caught.value.multiplicities == (3,), device.target.arch
        [member] = caught.value.exceptions
        assert isinstance(member, ValueError), device.target.arch
        assert "max() iterable argument is empty" in str(member), device.target.arch
        assert any("empty_fold" in note for note in member.__notes__), device.target.arch


def test_a_whole_tensor_as_an_assert_message_is_refused_at_capture_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=re.escape("cannot be a raise argument")):
            tensor_message[device](
                krn.tensor(X, device=device), krn.zeros(3, dtype=T.f32, device=device), launch=Items(3)
            )
