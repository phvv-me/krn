"""Exception regions inside a kernel on every device `krn.devices()` lists.

A `try` with `except`, `else` and `finally` captures and runs, and `finally` runs last. Each form outside that shape is
refused at capture by name: a bare `except:`, `except*`, a host exception class, a handler's exception used as a value,
nesting deeper than four, and a user class that holds a property a device cannot carry.
"""

import re

import numpy as np
import pytest

import krn
from krn import Items, Vector, grid, kernel
from krn import types as T
from krn.errors import CaptureError


class Mine(ValueError):
    @property
    def code(self) -> int:
        return 7


@kernel
def regions(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            out[i] = 1.0
        except ValueError:
            out[i] = 2.0
        else:
            out[i] = 3.0
        finally:
            out[i] = 4.0


@kernel
def bare_except(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            out[i] = 1.0
        except:  # noqa: E722 the bare except is the construct the kernel refuses
            out[i] = 2.0


@kernel
def except_star(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            out[i] = 1.0
        except* ValueError:
            out[i] = 2.0


@kernel
def except_host_class(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            out[i] = 1.0
        except OSError:
            out[i] = 2.0


@kernel
def handler_value(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            out[i] = 1.0
        except ValueError as e:
            out[i] = e


@kernel
def depth_five(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            try:
                try:
                    try:
                        try:
                            out[i] = 1.0
                        except ValueError:
                            out[i] = 2.0
                    except ValueError:
                        out[i] = 2.0
                except ValueError:
                    out[i] = 2.0
            except ValueError:
                out[i] = 2.0
        except ValueError:
            out[i] = 2.0


@kernel
def user_class(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise Mine("zero")
            out[i] = 1.0
        except Mine:
            out[i] = -1.0


X = np.array([2.0, 0.0], np.float32)


def test_try_else_and_finally_capture_and_finally_runs_last_on_every_device() -> None:
    for device in krn.devices():
        out = krn.zeros(2, dtype=T.f32, device=device)
        regions[device](krn.tensor(X, device=device), out, launch=Items(2))
        np.testing.assert_array_equal(out.numpy(), [4.0, 4.0], err_msg=device.target.arch)


@pytest.mark.parametrize(
    ("kernel_fn", "reason"),
    [
        (bare_except, "a bare `except:` is not admitted; name the exception classes it handles"),
        (except_star, "`except*` is not admitted"),
        (except_host_class, "OSError is refused as host resources"),
        (handler_value, "the exception `e` of a handler is not a value: only `raise` and `raise ... from e` take it"),
        (depth_five, "try statements nest at most 4 deep; this one is depth 5"),
        (user_class, "a device class may hold only int, float, bool, str, or None constants"),
    ],
)
def test_a_region_outside_the_admitted_shape_is_refused_by_name_on_every_device(kernel_fn, reason: str) -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=re.escape(reason)):
            kernel_fn[device](krn.tensor(X, device=device), krn.zeros(2, dtype=T.f32, device=device), launch=Items(2))
