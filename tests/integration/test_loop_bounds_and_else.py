import re

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError


@kernel
def bound_is_read_once(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        n = x[i]
        for _ in range(n):
            n = n * 0
            out[i] += 1


@kernel
def while_test_is_recomputed(limit: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(limit):
        n = limit[i]
        k = 0
        while k < n:
            k += 1
            out[i] += 1


@kernel
def first_hit(x: Matrix[T.f32], key: Vector[T.f32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        found = 0
        for j in range(x.shape[1]):
            if x[i, j] == key[i]:
                found = j
                break
        else:
            found = 99
        out[i] = found


@kernel
def zero_trip_else(width: Vector[T.u32], out: Vector[T.i32]) -> None:
    for i in items(width):
        out[i] = 0
        for j in range(width[i]):
            out[i] = 1
            if j == 1:
                break
        else:
            out[i] = 9


@kernel
def while_else(limit: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(limit):
        n = limit[i]
        out[i] = 0
        while n > 0:
            n = n - 1
            if n == 2:
                out[i] = 5
                break
        else:
            out[i] += 1


@kernel
def nested_else(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = 0
        for _ in range(3):
            for k in range(2):
                if k == x[i]:
                    break
            else:
                out[i] += 1
        else:
            out[i] += 10


@kernel
def else_on_items(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = 1
    else:
        out[0] = 2


def first_hit_reference(rows: np.ndarray, keys: np.ndarray) -> np.ndarray:
    result = []
    for row, key in zip(rows, keys, strict=True):
        for j, value in enumerate(row):
            if value == key:
                result.append(j)
                break
        else:
            result.append(99)
    return np.array(result, np.int32)


def test_a_range_bound_is_read_once_and_a_while_test_is_recomputed_on_every_device() -> None:
    x = np.array([0, 1, 3, 5], np.uint32)
    for device in krn.devices():
        with device:
            out = np.zeros(x.size, np.uint32)
            bound_is_read_once(x, out)
            np.testing.assert_array_equal(out, x, err_msg=str(device.target.arch))

            out = np.zeros(x.size, np.uint32)
            while_test_is_recomputed(x, out)
            np.testing.assert_array_equal(out, x, err_msg=str(device.target.arch))


def test_a_loop_else_runs_only_without_break_and_after_a_zero_trip_loop_on_every_device() -> None:
    rows = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 9, 9, 9]], np.float32)
    keys = np.array([3, 7, 0], np.float32)
    limits = np.array([0, 1, 2, 3, 4], np.uint32)
    for device in krn.devices():
        with device:
            out = np.zeros(keys.size, np.int32)
            first_hit(rows, keys, out)
            np.testing.assert_array_equal(out, first_hit_reference(rows, keys), err_msg=str(device.target.arch))

            out = np.zeros(2, np.int32)
            zero_trip_else(np.array([0, 3], np.uint32), out)
            np.testing.assert_array_equal(out, [9, 1], err_msg=str(device.target.arch))

            out = np.zeros(limits.size, np.uint32)
            while_else(limits, out)
            want = [5 if n > 2 else 1 for n in limits.tolist()]
            np.testing.assert_array_equal(out, want, err_msg=str(device.target.arch))

            out = np.zeros(2, np.uint32)
            nested_else(np.array([0, 5], np.uint32), out)
            np.testing.assert_array_equal(out, [10, 13], err_msg=str(device.target.arch))


def test_an_else_on_items_is_refused_by_name_at_capture_on_every_device() -> None:
    for device in krn.devices():
        with device, pytest.raises(CaptureError, match=re.escape("`else` on `items(n)` would run once per thread")):
            else_on_items(np.zeros(4, np.uint32), np.zeros(4, np.uint32))
