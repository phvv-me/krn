"""An `if` statement whose test is a tile, on every device `krn.devices()` lists.

A function written with `if`, `else` and an early `return` serves one value and a tile alike. On one value the `if`
is a branch. On a tile each element takes the value of the arm its own test picks: both arms are computed and the
names they assign are selected, as `where` selects. So the tile result equals the result of the same function on
each element. An arm of a tile `if` only assigns names; a store in one is refused by name, since it would run for
the elements of the other arm too.
"""

import numpy as np
import pytest

import krn
from krn import Matrix, block, items, kernel, math
from krn import types as T
from krn.errors import CaptureError


@kernel
def folded(x):
    """An early return, an `if` with an `else` of 2 names, and names that only the later path binds."""
    if x.is_(T.nan):
        return x
    size = math.abs(x)
    if size < 1.0:
        scaled = size * 2.0
        rest = size + 1.0
    else:
        scaled = math.sqrt(size)
        rest = size * 0.25
    return math.copysign(scaled + rest, x)


@kernel
def stepped(x):
    """A name with a value before the `if`, which one arm alone assigns again."""
    value = x * 0.5
    if x > 1.0:
        value = value + 10.0
    return value


@kernel
def folded_each(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i, j in items(x):
        out[i, j] = folded(x[i, j]) + stepped(x[i, j])


@kernel
def folded_tile(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = folded(x[rows, cols]) + stepped(x[rows, cols])


@kernel
def stored_in_an_arm(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    if x[rows, cols] > 0.0:
        out[rows, cols] = x[rows, cols]


def expected(values: np.ndarray) -> np.ndarray:
    """`folded` plus `stepped` of each value, as NumPy computes them: float32 of the shape of `values`."""
    size = np.abs(values)
    chosen = np.copysign(np.where(size < 1.0, size * 3.0 + 1.0, np.sqrt(size) + size * 0.25), values)
    total = np.where(np.isnan(values), values, chosen) + values * np.float32(0.5) + np.where(values > 1.0, 10.0, 0.0)
    return total.astype(np.float32)


def test_an_if_on_a_tile_gives_each_element_the_value_of_its_own_arm_on_every_device() -> None:
    values = np.random.default_rng(1).uniform(-4, 4, (8, 8)).astype(np.float32)
    values[0, :3] = [np.nan, 0.0, -0.0]
    for device in krn.devices():
        one, many = np.zeros_like(values), np.zeros_like(values)
        folded_each[device](values, one)
        folded_tile[device](values, many)
        assert np.array_equal(one, many, equal_nan=True), device.target.arch
        np.testing.assert_allclose(many, expected(values), rtol=1e-6, err_msg=device.target.arch)


def test_a_store_in_an_arm_of_an_if_on_a_tile_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match="an `if` on a tile selects values"):
            stored_in_an_arm[device](np.zeros((8, 8), np.float32), np.zeros((8, 8), np.float32))
