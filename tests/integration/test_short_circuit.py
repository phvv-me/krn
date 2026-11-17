"""Short circuits on every device `krn.devices()` lists, against Python's own `and`, `or`, chained comparisons and
`any`/`all` run on the same values. A term that decides `any` or `all` ends the fold, a guard's right operand runs
only when the guard holds, and each operand of a chain is evaluated once. Each case counts the terms it evaluates in a
tensor, so a term that runs when Python would skip it changes the count. A non-bool operand is refused at capture.
"""

import re

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError


def decide(counter: Vector[T.u32], i: T.i64, value: T.f32) -> T.u1:
    counter[i] += 1
    return T.u1(value > 1.0)


def tally(counter: Vector[T.u32], i: T.i64) -> T.u1:
    counter[i] += 1
    return T.u1(True)


def seen(counter: Vector[T.u32], i: T.i64, value: T.f32) -> T.f32:
    counter[i] += 1
    return value


@kernel
def any_counted(x: Vector[T.f32], counter: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = any(decide(counter, i, x[j]) for j in range(0, 100))


@kernel
def all_counted(x: Vector[T.f32], counter: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = all(decide(counter, i, x[j]) for j in range(0, 100))


@kernel
def two_clauses_counted(x: Vector[T.f32], counter: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = any(decide(counter, i, x[j]) for j in range(4) for k in range(2))


@kernel
def guard_counted(x: Vector[T.f32], n: int, counter: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(out.shape[0]):
        out[i] = i < n and decide(counter, i, x[i])


@kernel
def or_counted(x: Vector[T.f32], counter: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] > 0.0 or tally(counter, i)


@kernel
def and_counted(x: Vector[T.f32], counter: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] > 0.0 and tally(counter, i)


@kernel
def chain_counted(x: Vector[T.f32], counter: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = 0.0 < seen(counter, i, x[i]) < 2.0


@kernel
def non_bool_operand(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] or 1.0


def tally_reference(counter: list[int], i: int) -> bool:
    counter[i] += 1
    return True


def test_any_and_all_stop_at_the_term_that_decides_them_on_every_device() -> None:
    decisive_first = np.array([2.0, 0.0, 0.0, 0.0], np.float32)
    falsy_first = np.array([0.0, 2.0, 2.0, 2.0], np.float32)
    for device in krn.devices():
        counter, out = np.zeros(4, np.uint32), np.zeros(4, np.bool_)
        any_counted[device](decisive_first, counter, out)
        np.testing.assert_array_equal(out, [True] * 4, err_msg=str(device.target.arch))
        assert counter.tolist() == [1] * 4, device.target.arch  # the first term decides `any`

        counter, out = np.zeros(4, np.uint32), np.zeros(4, np.bool_)
        all_counted[device](falsy_first, counter, out)
        np.testing.assert_array_equal(out, [False] * 4, err_msg=str(device.target.arch))
        assert counter.tolist() == [1] * 4, device.target.arch  # the first term decides `all`

        counter, out = np.zeros(4, np.uint32), np.zeros(4, np.bool_)
        all_counted[device](decisive_first, counter, out)
        np.testing.assert_array_equal(out, [False] * 4, err_msg=str(device.target.arch))
        assert counter.tolist() == [2] * 4, device.target.arch  # the second term decides `all`

        counter, out = np.zeros(4, np.uint32), np.zeros(4, np.bool_)
        two_clauses_counted[device](decisive_first, counter, out)
        np.testing.assert_array_equal(out, [True] * 4, err_msg=str(device.target.arch))
        # a second clause makes `fold` evaluate every term, as its docstring documents
        assert counter.tolist() == [8] * 4, device.target.arch


def test_a_guard_and_a_chain_evaluate_each_operand_only_as_python_does_on_every_device() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    for device in krn.devices():
        counter, out = np.zeros(4, np.uint32), np.zeros(4, np.bool_)
        guard_counted[device](x, 2, counter, out)
        np.testing.assert_array_equal(out, [i < 2 and x[i] > 1.0 for i in range(4)], err_msg=str(device.target.arch))
        assert counter.tolist() == [1, 1, 0, 0], device.target.arch

        values = np.array([-1.0, 0.5, 2.0, 3.0], np.float32)
        counter, out = np.zeros(4, np.uint32), np.zeros(4, np.bool_)
        chain_counted[device](values, counter, out)
        np.testing.assert_array_equal(out, [0.0 < v < 2.0 for v in values.tolist()], err_msg=str(device.target.arch))
        assert counter.tolist() == [1] * 4, device.target.arch  # the middle operand is evaluated once


def test_or_and_and_run_their_right_operand_only_when_the_left_does_not_decide_on_every_device() -> None:
    x = np.array([1.0, -1.0, 2.0, -3.0], np.float32)
    for device in krn.devices():
        counter, out = np.zeros(4, np.uint32), np.zeros(4, np.bool_)
        or_counted[device](x, counter, out)
        want_counter = [0] * 4
        want_out = [v > 0 or tally_reference(want_counter, i) for i, v in enumerate(x.tolist())]
        np.testing.assert_array_equal(out, want_out, err_msg=str(device.target.arch))
        assert counter.tolist() == want_counter, device.target.arch

        counter, out = np.zeros(4, np.uint32), np.zeros(4, np.bool_)
        and_counted[device](x, counter, out)
        want_counter = [0] * 4
        want_out = [v > 0 and tally_reference(want_counter, i) for i, v in enumerate(x.tolist())]
        np.testing.assert_array_equal(out, want_out, err_msg=str(device.target.arch))
        assert counter.tolist() == want_counter, device.target.arch


def test_a_non_bool_operand_is_refused_by_name_at_capture_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=re.escape("condition must be u1, got f32")):
            non_bool_operand[device](np.zeros(4, np.float32), np.zeros(4, np.float32))
