"""`finally` inside a kernel on every device `krn.devices()` lists.

A `finally` runs once in every lane, on the normal path and on the path where the body's error leaves the `try`, and
the error still arrives after it. A bare `raise` in `finally` re-raises the pending error, and with no pending error it
raises `RuntimeError`, as CPython does.
"""

import re

import numpy as np
import pytest

import krn
from krn import Items, Vector, grid, kernel
from krn import types as T


@kernel
def cleanup(x: Vector[T.f32], count: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
        finally:
            count[i] = count[i] + 1.0


@kernel
def reraise_in_finally(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            out[i] = 1.0
        finally:
            raise


def test_finally_runs_once_per_lane_and_the_uncaught_error_arrives_after_it_on_every_device() -> None:
    x = np.array([2.0, 0.0, 4.0, 8.0], np.float32)
    for device in krn.devices():
        count = krn.zeros(4, dtype=T.f32, device=device)
        with pytest.raises(ValueError) as caught:
            cleanup[device](krn.tensor(x, device=device), count, launch=Items(4))
            device.sync()
        assert str(caught.value) == "zero"
        np.testing.assert_array_equal(count.numpy(), [1.0, 1.0, 1.0, 1.0], err_msg=device.target.arch)


def test_a_bare_raise_in_finally_rethrows_a_pending_error_on_every_device() -> None:
    for device in krn.devices():
        out = krn.zeros(1, dtype=T.f32, device=device)
        with pytest.raises(ValueError) as caught:
            reraise_in_finally[device](krn.tensor(np.array([0.0], np.float32), device=device), out, launch=Items(1))
            device.sync()
        assert str(caught.value) == "zero", device.target.arch
        np.testing.assert_array_equal(out.numpy(), [0.0], err_msg=device.target.arch)


@pytest.mark.xfail(strict=True, reason="waits for the IL: exception regions (Try) are not built yet")
def test_a_bare_raise_in_finally_without_a_pending_error_raises_runtime_error_on_every_device() -> None:
    for device in krn.devices():
        out = krn.zeros(1, dtype=T.f32, device=device)
        with pytest.raises(RuntimeError, match=re.escape("No active exception to reraise")):
            reraise_in_finally[device](krn.tensor(np.array([2.0], np.float32), device=device), out, launch=Items(1))
            device.sync()
        np.testing.assert_array_equal(out.numpy(), [1.0], err_msg=device.target.arch)
