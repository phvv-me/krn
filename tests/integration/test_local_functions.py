"""Local functions of a kernel body on every device `krn.devices()` lists: a `def` or a `lambda` is a helper expanded
where it is called, it reads the enclosing scope at each call, and the forms krn does not admit are refused by name
before any launch: recursion, a helper returned or stored, a decorator, a default that reads a runtime value, and
`nonlocal`."""

from collections.abc import Callable

import numpy as np
import pytest

import krn
from krn import T, Vector, items, kernel
from krn.errors import CaptureError

X = np.array([0.5, 2, 3, 0.25], dtype=np.float32)


def apply(f: Callable[[T.f32], T.f32], v: T.f32) -> T.f32:
    return f(v)


@kernel
def closure_over_scope(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    scale = 3.0

    def mix(v: T.f32) -> T.f32:
        return v * scale + k

    for i in items(x.shape[0]):
        k = x[i] * 0.5
        out[i] = mix(x[i])


@kernel
def lambda_argument(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    bias = 1.5
    for i in items(x.shape[0]):
        out[i] = apply(lambda v: v * 2.0 + bias, x[i])


@kernel
def twice_per_element(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    def add(v: T.f32) -> T.f32:
        return v + base

    for i in items(x.shape[0]):
        base = x[i]
        out[i] = add(T.f32(1.0)) + add(T.f32(2.0))


@kernel
def recursive_local(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    def down(v: T.f32) -> T.f32:
        return down(v - 1.0)

    for i in items(x.shape[0]):
        out[i] = down(x[i])


@kernel
def stored_local(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    def helper(v: T.f32) -> T.f32:
        return v

    _pair = (helper, 1)
    for i in items(x.shape[0]):
        out[i] = x[i]


@kernel
def decorated_local(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    @kernel
    def helper(v: T.f32) -> T.f32:
        return v

    for i in items(x.shape[0]):
        out[i] = helper(x[i])


@kernel
def runtime_default(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):

        def helper(v: T.f32, w: T.f32 = x[0]) -> T.f32:
            return v + w

        out[i] = helper(x[i])


@kernel
def nonlocal_bump(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    count = 0.0

    def bump(v: T.f32) -> T.f32:
        nonlocal count
        count = count + v
        return count

    for i in items(x.shape[0]):
        out[i] = bump(x[i])


REFUSALS = (
    (recursive_local, "calls itself: recursion is not supported"),
    (stored_local, "a local function cannot be stored in a sequence"),
    (decorated_local, "a decorator on a local `def` is not supported"),
    (runtime_default, "reads a runtime value"),
    (nonlocal_bump, "`nonlocal` is not supported: return the new value and assign it"),
)


def test_a_local_function_reads_the_enclosing_scope_on_every_device() -> None:
    for device in krn.devices():
        out = np.zeros_like(X)
        closure_over_scope[device](X, out)
        np.testing.assert_array_equal(out, X * np.float32(3.0) + X * np.float32(0.5), err_msg=str(device.target.arch))

        out = np.zeros_like(X)
        lambda_argument[device](X, out)
        np.testing.assert_array_equal(out, X * np.float32(2.0) + np.float32(1.5), err_msg=str(device.target.arch))

        out = np.zeros_like(X)
        twice_per_element[device](X, out)
        np.testing.assert_array_equal(out, np.float32(3.0) + X * np.float32(2.0), err_msg=str(device.target.arch))


def test_a_local_function_form_krn_does_not_admit_is_refused_by_name_on_every_device() -> None:
    for kernel_fn, reason in REFUSALS:
        for device in krn.devices():
            with pytest.raises(CaptureError, match=reason):
                kernel_fn[device](X, np.zeros_like(X))
