"""The `checked_*` integer forms on every device `krn.devices()` lists. Hypothesis draws operands whose exact results
lie in range, and each form must return Python's exact integer; drawn operands whose exact result leaves the type must
make the launch raise. The reference is Python's integers, which share no code with the kernel."""

from functools import partial

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import KernelErrorGroup
from tests.helpers.named_refusals import ran


@kernel
def checked_i32(
    a: Vector[T.i32], b: Vector[T.i32], total: Vector[T.i32], difference: Vector[T.i32], product: Vector[T.i32]
) -> None:
    for i in items(a.shape[0]):
        total[i] = math.checked_add(a[i], b[i])
        difference[i] = math.checked_sub(a[i], b[i])
        product[i] = math.checked_mul(a[i], b[i])


@kernel
def checked_add_i32(a: Vector[T.i32], b: Vector[T.i32], total: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        total[i] = math.checked_add(a[i], b[i])


@kernel
def checked_sub_u16(a: Vector[T.u16], b: Vector[T.u16], difference: Vector[T.u16]) -> None:
    for i in items(a.shape[0]):
        difference[i] = math.checked_sub(a[i], b[i])


def _pairs(low: int, high: int) -> st.SearchStrategy[list[tuple[int, int]]]:
    pair = st.tuples(st.integers(low, high), st.integers(low, high))
    return st.lists(pair, min_size=1, max_size=200)


def _in_i32(value: int) -> bool:
    return -(2**31) <= value < 2**31


@settings(max_examples=25, deadline=None)
@given(_pairs(-(2**15), 2**15 - 1))
def test_checked_i32_forms_equal_python_integers_when_the_results_fit_on_every_device(
    pairs: list[tuple[int, int]],
) -> None:
    a = np.array([x for x, _ in pairs], np.int32)
    b = np.array([y for _, y in pairs], np.int32)
    want = [[x + y for x, y in pairs], [x - y for x, y in pairs], [x * y for x, y in pairs]]
    assert all(_in_i32(value) for row in want for value in row)
    for device in krn.devices():
        outs = [np.zeros_like(a) for _ in want]
        if ran(device, partial(checked_i32[device], a, b, *outs, launch=Items(a.size))):
            for got, expect in zip(outs, want, strict=True):
                np.testing.assert_array_equal(got, expect)


@settings(max_examples=25, deadline=None)
@given(_pairs(2**30, 2**31 - 1))
def test_checked_add_raises_when_the_exact_sum_leaves_i32_on_every_device(pairs: list[tuple[int, int]]) -> None:
    a = np.array([x for x, _ in pairs], np.int32)
    b = np.array([y for _, y in pairs], np.int32)
    assert all(not _in_i32(x + y) for x, y in pairs)
    for device in krn.devices():
        launch = partial(checked_add_i32[device], a, b, np.zeros_like(a), launch=Items(a.size))
        try:
            completed = ran(device, launch)
        except OverflowError, KernelErrorGroup:
            continue
        assert not completed, f"checked_add on {device} returned for sums outside i32"


@settings(max_examples=25, deadline=None)
@given(_pairs(0, 2**16 - 1))
def test_checked_sub_u16_equals_python_integers_when_the_difference_is_not_negative_on_every_device(
    pairs: list[tuple[int, int]],
) -> None:
    kept = [(x, y) for x, y in pairs if x >= y]
    assume(kept)
    a = np.array([x for x, _ in kept], np.uint16)
    b = np.array([y for _, y in kept], np.uint16)
    want = [x - y for x, y in kept]
    for device in krn.devices():
        out = np.zeros_like(a)
        if ran(device, partial(checked_sub_u16[device], a, b, out, launch=Items(a.size))):
            np.testing.assert_array_equal(out, want)
