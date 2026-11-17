"""Loop exits on every device `krn.devices()` lists, against the same loops run in Python. A `break` leaves only its own
loop and a `continue` skips only its own pass, in a `range`, a reversed range, `items`, a `while`, an `enumerate` and a
generator that `yield`s. A `break` over a generator is refused by name at capture, while its `continue` is accepted.
"""

import re
from collections.abc import Iterator

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError


@kernel
def sum_until_negative(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        total = T.f32(0.0)
        for j in range(x.shape[1]):
            if x[i, j] < 0.0:
                break
            total += x[i, j]
        out[i] = total


@kernel
def nested_break(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        total = T.u32(0)
        for _ in range(4):
            for k in range(4):
                if k == x[i]:
                    break
                total += 1
        out[i] = total


@kernel
def break_in_else(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        total = T.u32(0)
        for j in range(5):
            if j < x[i]:
                total += 1
            else:
                break
        out[i] = total


@kernel
def reversed_break(x: Matrix[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        found = T.u32(9)
        for j in reversed(range(x.shape[1])):
            if x[i, j] == 0:
                found = T.u32(j)
                break
        out[i] = found


@kernel
def continue_in_range(x: Matrix[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        total = T.u32(0)
        for j in range(x.shape[1]):
            if j % 2 == 1:
                continue
            total += x[i, j]
        out[i] = total


@kernel
def continue_in_items(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        if x[i] % 2 == 1:
            continue
        out[i] = x[i] + 1


@kernel
def continue_in_while(limit: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(limit.shape[0]):
        bound = limit[i]
        n = T.u32(0)
        total = T.u32(0)
        while n < bound:
            n = n + 1
            if n % 2 == 1:
                continue
            total = total + 1
        out[i] = total


@kernel
def continue_in_enumerate(out: Vector[T.i64]) -> None:
    for i in items(out.shape[0]):
        total = T.i64(0)
        for j, v in enumerate(range(2, 6)):
            if v == 3:
                continue
            total += j * 10 + v
        out[i] = total


@kernel
def values(x: Vector[T.f32], width: T.u32) -> Iterator[T.f32]:
    for k in range(width):
        yield x[k]


@kernel
def generator_continue(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        total = T.f32(0.0)
        for v in values(x, T.u32(4)):
            if v < 0.0:
                continue
            total += v
        out[i] = total


@kernel
def generator_break(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        total = T.f32(0.0)
        for v in values(x, T.u32(4)):
            if v > 2.0:
                break
            total += v
        out[i] = total


def test_a_break_leaves_only_its_own_loop_on_every_device() -> None:
    rows = np.array([[1, 2, -1, 4], [3, 3, 3, 3], [-2, 1, 1, 1]], np.float32)
    for device in krn.devices():
        out = np.zeros(3, np.float32)
        sum_until_negative[device](rows, out)
        np.testing.assert_array_equal(out, [3.0, 12.0, 0.0], err_msg=str(device.target.arch))

        out = np.zeros(7, np.uint32)
        nested_break[device](np.arange(7, dtype=np.uint32), out)
        np.testing.assert_array_equal(out, [0, 4, 8, 12, 16, 16, 16], err_msg=str(device.target.arch))

        out = np.zeros(4, np.uint32)
        break_in_else[device](np.array([0, 2, 5, 9], np.uint32), out)
        np.testing.assert_array_equal(out, [0, 2, 5, 5], err_msg=str(device.target.arch))

        out = np.zeros(3, np.uint32)
        reversed_break[device](np.array([[1, 0, 0, 2], [1, 2, 3, 4], [0, 1, 0, 1]], np.uint32), out)
        np.testing.assert_array_equal(out, [2, 9, 2], err_msg=str(device.target.arch))


def test_a_continue_skips_only_its_own_pass_in_range_items_while_and_enumerate_on_every_device() -> None:
    grid = np.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], np.uint32)
    values_in = np.arange(300, dtype=np.uint32)
    limits = np.array([0, 1, 4, 7], np.uint32)
    for device in krn.devices():
        out = np.zeros(2, np.uint32)
        continue_in_range[device](grid, out)
        want = [sum(row[j] for j in range(0, 6, 2)) for row in grid.tolist()]
        np.testing.assert_array_equal(out, want, err_msg=str(device.target.arch))

        out = np.zeros(values_in.size, np.uint32)
        continue_in_items[device](values_in, out)
        np.testing.assert_array_equal(
            out, np.where(values_in % 2 == 1, 0, values_in + 1), err_msg=str(device.target.arch)
        )

        out = np.zeros(limits.size, np.uint32)
        continue_in_while[device](limits, out)
        np.testing.assert_array_equal(out, [0, 0, 2, 3], err_msg=str(device.target.arch))

        out = np.zeros(2, np.int64)
        continue_in_enumerate[device](out)
        want = sum(j * 10 + v for j, v in enumerate(range(2, 6)) if v != 3)
        np.testing.assert_array_equal(out, [want, want], err_msg=str(device.target.arch))


def test_a_continue_over_a_generator_runs_and_a_break_over_one_is_refused_by_name_on_every_device() -> None:
    x = np.array([1.0, -2.0, 3.0, -4.0], np.float32)
    for device in krn.devices():
        out = np.zeros(2, np.float32)
        generator_continue[device](x, out)
        np.testing.assert_array_equal(out, [4.0, 4.0], err_msg=str(device.target.arch))

        with pytest.raises(
            CaptureError,
            match=re.escape(
                "`break` is not supported in a loop over a generator (its body is expanded at each `yield`); "
                "loop with `range` and index the data"
            ),
        ):
            generator_break[device](x, np.zeros(2, np.float32))
