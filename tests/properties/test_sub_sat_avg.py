"""Saturating add and subtract and the rounded-half-up average of 8- and 16-bit integers on every device `krn.devices()`
lists. Hypothesis draws the lanes over each type's full range, and the reference is Python's integers, which clamp and
round by the documented contracts: `saturating_*` clamps to the type, and `avg` is floor((a + b + 1) / 2)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T


@kernel
def lanes_i8(a: Vector[T.i8], b: Vector[T.i8], total: Vector[T.i8], clamped: Vector[T.i8], mid: Vector[T.i8]) -> None:
    for i in items(a.shape[0]):
        total[i] = math.saturating_add(a[i], b[i])
        clamped[i] = math.saturating_sub(a[i], b[i])
        mid[i] = math.avg(a[i], b[i])


@kernel
def lanes_u16(
    a: Vector[T.u16], b: Vector[T.u16], total: Vector[T.u16], clamped: Vector[T.u16], mid: Vector[T.u16]
) -> None:
    for i in items(a.shape[0]):
        total[i] = math.saturating_add(a[i], b[i])
        clamped[i] = math.saturating_sub(a[i], b[i])
        mid[i] = math.avg(a[i], b[i])


def clamp(value: int, dtype: type[np.integer]) -> int:
    info = np.iinfo(dtype)
    return min(max(value, info.min), info.max)


def check_lanes(lanes: krn.Kernel, dtype: type[np.integer], pairs: list[tuple[int, int]]) -> None:
    a = np.array([x for x, _ in pairs], dtype)
    b = np.array([y for _, y in pairs], dtype)
    want = (
        [clamp(x + y, dtype) for x, y in pairs],
        [clamp(x - y, dtype) for x, y in pairs],
        [(x + y + 1) // 2 for x, y in pairs],
    )
    for device in krn.devices():
        outs = [np.zeros_like(a) for _ in want]
        lanes[device](a, b, *outs, launch=Items(a.size))
        for got, expect in zip(outs, want, strict=True):
            np.testing.assert_array_equal(got, expect)


@settings(max_examples=20, deadline=None)
@given(st.data())
def test_8_bit_signed_lanes_equal_python_integers_on_every_device(data: st.DataObject) -> None:
    info = np.iinfo(np.int8)
    pairs = data.draw(
        st.lists(st.tuples(st.integers(info.min, info.max), st.integers(info.min, info.max)), min_size=1, max_size=200)
    )
    check_lanes(lanes_i8, np.int8, pairs)


@settings(max_examples=20, deadline=None)
@given(st.data())
def test_16_bit_unsigned_lanes_equal_python_integers_on_every_device(data: st.DataObject) -> None:
    info = np.iinfo(np.uint16)
    pairs = data.draw(
        st.lists(st.tuples(st.integers(info.min, info.max), st.integers(info.min, info.max)), min_size=1, max_size=200)
    )
    check_lanes(lanes_u16, np.uint16, pairs)
