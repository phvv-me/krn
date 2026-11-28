"""Handlers inside a kernel on every device `krn.devices()` lists: a `try` matches only its own classes and their
subclasses, an `else` runs only when the body does not raise and its own error is not caught by the same `try`, a bare
`raise` rethrows the same error, and `raise ... from None` suppresses the context.

Each case uses two lanes, the second failing, so the other lane's write shows that the failure stops only its own lane.
"""

import re

import numpy as np
import pytest

import krn
from krn import Items, Vector, grid, kernel
from krn import types as T
from krn.errors import CaptureError


@kernel
def unmatched(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            y[i] = 1.0
        except KeyError:
            y[i] = -1.0


@kernel
def subclass(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ZeroDivisionError("zero")
            y[i] = 1.0
        except ArithmeticError:
            y[i] = -1.0


@kernel
def with_else(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
        except ValueError:
            y[i] = -1.0
        else:
            y[i] = 2.0


@kernel
def else_raises(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
        except ValueError:
            y[i] = -1.0
        else:
            raise ValueError("in else")


@kernel
def rethrow(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            y[i] = 1.0
        except ValueError:
            raise


@kernel
def wrap_none(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            y[i] = 1.0
        except ValueError:
            raise RuntimeError("wrapped") from None


@kernel
def tuple_handler(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise KeyError("zero")
            y[i] = 1.0
        except ValueError, KeyError:
            y[i] = -1.0


@kernel
def nested(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            try:
                if x[i] == 0.0:
                    raise ValueError("inner")
                y[i] = 1.0
            except ValueError:
                y[i] = -1.0
        except KeyError:
            y[i] = -2.0


@kernel
def base_exception(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            y[i] = 1.0
        except BaseException:  # noqa: BLE001 the kernel refuses this clause by name
            y[i] = 2.0


X = np.array([2.0, 0.0], np.float32)


def test_an_unmatched_error_skips_the_handler_and_the_other_lane_keeps_its_write_on_every_device() -> None:
    for device in krn.devices():
        y = krn.zeros(2, dtype=T.f32, device=device)
        with pytest.raises(ValueError) as caught:
            unmatched[device](krn.tensor(X, device=device), y, launch=Items(2))
            device.sync()
        assert str(caught.value) == "zero"
        np.testing.assert_array_equal(y.numpy(), [1.0, 0.0], err_msg=device.target.arch)


def test_a_subclass_of_the_handled_class_is_caught_on_every_device() -> None:
    for device in krn.devices():
        y = krn.zeros(2, dtype=T.f32, device=device)
        subclass[device](krn.tensor(X, device=device), y, launch=Items(2))
        np.testing.assert_array_equal(y.numpy(), [1.0, -1.0], err_msg=device.target.arch)


def test_an_else_block_runs_only_when_the_body_does_not_raise_on_every_device() -> None:
    for device in krn.devices():
        y = krn.zeros(2, dtype=T.f32, device=device)
        with_else[device](krn.tensor(X, device=device), y, launch=Items(2))
        np.testing.assert_array_equal(y.numpy(), [2.0, -1.0], err_msg=device.target.arch)


def test_an_error_raised_in_else_is_delivered_bare_and_not_caught_by_its_own_try_on_every_device() -> None:
    for device in krn.devices():
        y = krn.zeros(2, dtype=T.f32, device=device)
        with pytest.raises(ValueError) as caught:
            else_raises[device](krn.tensor(X, device=device), y, launch=Items(2))
            device.sync()
        assert str(caught.value) == "in else"
        np.testing.assert_array_equal(y.numpy(), [0.0, -1.0], err_msg=device.target.arch)


def test_a_bare_raise_rethrows_the_same_error_without_a_cause_on_every_device() -> None:
    for device in krn.devices():
        y = krn.zeros(2, dtype=T.f32, device=device)
        with pytest.raises(ValueError) as caught:
            rethrow[device](krn.tensor(X, device=device), y, launch=Items(2))
            device.sync()
        assert str(caught.value) == "zero" and caught.value.__cause__ is None
        np.testing.assert_array_equal(y.numpy(), [1.0, 0.0], err_msg=device.target.arch)


@pytest.mark.xfail(strict=True, reason="waits for the IL: exception regions (Try) are not built yet")
def test_raise_from_none_delivers_its_error_with_no_cause_and_suppressed_context_on_every_device() -> None:
    for device in krn.devices():
        y = krn.zeros(2, dtype=T.f32, device=device)
        with pytest.raises(RuntimeError) as caught:
            wrap_none[device](krn.tensor(X, device=device), y, launch=Items(2))
            device.sync()
        assert str(caught.value) == "wrapped"
        assert caught.value.__cause__ is None and caught.value.__suppress_context__
        np.testing.assert_array_equal(y.numpy(), [1.0, 0.0], err_msg=device.target.arch)


def test_a_tuple_of_classes_and_a_nested_try_are_admitted_on_every_device() -> None:
    for device in krn.devices():
        y = krn.zeros(2, dtype=T.f32, device=device)
        tuple_handler[device](krn.tensor(X, device=device), y, launch=Items(2))
        np.testing.assert_array_equal(y.numpy(), [1.0, -1.0], err_msg=device.target.arch)
        y = krn.zeros(2, dtype=T.f32, device=device)
        nested[device](krn.tensor(X, device=device), y, launch=Items(2))
        np.testing.assert_array_equal(y.numpy(), [1.0, -1.0], err_msg=device.target.arch)


def test_except_base_exception_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=re.escape("`except BaseException` is not admitted")):
            base_exception[device](
                krn.tensor(X, device=device), krn.zeros(2, dtype=T.f32, device=device), launch=Items(2)
            )
