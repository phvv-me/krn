import numpy as np
import pytest

import krn
from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def absolute(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = abs(x[i])


def test_abs_wraps_the_signed_minimum_and_is_exact_elsewhere_on_every_device() -> None:
    lowest = np.iinfo(np.int32).min
    x = np.array([lowest, -5, 0, 7, np.iinfo(np.int32).max], np.int32)
    want = np.array([lowest, 5, 0, 7, np.iinfo(np.int32).max], np.int32)
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            absolute(x, out)
            np.testing.assert_array_equal(out, want, err_msg=f"abs on {device}")


@kernel
def checked_absolute(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = math.checked_abs(x[i])


def test_checked_abs_raises_for_the_signed_minimum_on_every_device() -> None:
    lowest = np.iinfo(np.int32).min
    for device in krn.devices():
        with device:
            ok = np.array([-5, 0, 7], np.int32)
            out = np.zeros_like(ok)
            checked_absolute(ok, out)
            np.testing.assert_array_equal(out, np.array([5, 0, 7], np.int32), err_msg=f"checked_abs on {device}")
            with pytest.raises(OverflowError):
                checked_absolute(np.array([lowest], np.int32), np.zeros(1, np.int32))
