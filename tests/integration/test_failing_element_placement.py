"""A tile element whose check fails stores nothing, and every other element of the tile keeps its result, on every
device `krn.devices()` lists.

The check is an `i8` product that overflows (`math.checked_mul`) or an `i32` floor division by -1 of the smallest
integer, and its value is read through a named binding or written directly. The failing element sits at the first and
last cells of the matrix, in the middle of a row, in the first column, and in several places at once. The tile of
4 by 8 gives each lane one element on a GPU; the tile of 16 by 32 gives a lane several, and a CPU lane every one, so a
failure must not take the elements its lane also owns. One failing element is delivered bare and several as a group.

A loop runs the same statements three times. The element that fails keeps what was stored before its check failed,
and every later round holds it back, whether the store stands before the check in the loop body or after it.
"""

from collections.abc import Callable

import numpy as np
import pytest

import krn
from krn import Matrix, block, host, kernel, math
from krn import types as T
from krn.errors import KernelErrorGroup

SMALL = (8, 16)
LARGE = (32, 64)
ROUNDS = 3
INT_MIN = np.iinfo(np.int32).min
FAILING = ((), ((0, 1),), ((3, 5),), ((0, 0),), ((7, 15),), ((0, 1), (2, 2), (7, 9)))
DEVICES = pytest.mark.parametrize("device", list(krn.devices()), ids=lambda device: device.target.arch)


@kernel
def product_bound(x: Matrix[T.i8], y: Matrix[T.i8]) -> None:
    rows, cols = block.tile(4, 8)
    t = math.checked_mul(x[rows, cols], 2)
    y[rows, cols] = t + 1


@kernel
def product_direct(x: Matrix[T.i8], y: Matrix[T.i8]) -> None:
    rows, cols = block.tile(4, 8)
    y[rows, cols] = math.checked_mul(x[rows, cols], 2) + 1


@kernel
def product_chain(x: Matrix[T.i8], y: Matrix[T.i8]) -> None:
    rows, cols = block.tile(4, 8)
    t = math.checked_mul(x[rows, cols], 2)
    y[rows, cols] = math.checked_add(t, 20)


@kernel
def product_wide_tile(x: Matrix[T.i8], y: Matrix[T.i8]) -> None:
    rows, cols = block.tile(16, 32)
    t = math.checked_mul(x[rows, cols], 2)
    y[rows, cols] = t + 1


@kernel
def division_bound(a: Matrix[T.i32], y: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4, 8)
    t = a[rows, cols] // -1
    y[rows, cols] = t + 1


@kernel
def division_direct(a: Matrix[T.i32], y: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4, 8)
    y[rows, cols] = a[rows, cols] // -1 + 1


@kernel
def store_then_check_in_a_loop(x: Matrix[T.i8], count: Matrix[T.i8], y: Matrix[T.i8]) -> None:
    rows, cols = block.tile(4, 8)
    for _round in range(3):
        count[rows, cols] = count[rows, cols] + 1
        y[rows, cols] = math.checked_mul(x[rows, cols], 2)


@kernel
def check_then_store_in_a_loop(x: Matrix[T.i8], y: Matrix[T.i8]) -> None:
    rows, cols = block.tile(4, 8)
    for _round in range(3):
        t = math.checked_mul(x[rows, cols], 2)
        y[rows, cols] = y[rows, cols] + t


def wrapped(values: np.ndarray, bits: int) -> np.ndarray:
    """`values` reduced to the signed integers of `bits` bits, as the device wraps them."""
    half = 1 << (bits - 1)
    return (values.astype(np.int64) + half) % (2 * half) - half


def small_values(shape: tuple[int, int], failing: tuple, culprit: int, dtype: type[np.generic]) -> np.ndarray:
    """Small integers everywhere, and `culprit`, the value whose check fails, at each failing cell."""
    values = np.random.default_rng(3).integers(-5, 6, size=shape).astype(dtype)
    for cell in failing:
        values[cell] = culprit
    return values


def run(
    function: krn.Kernel,
    device: host.Device,
    values: np.ndarray,
    dtype: type[T.Scalar],
    failing: tuple,
    *,
    outputs: int = 1,
) -> tuple[np.ndarray, ...]:
    """The outputs of `function` on `values` resident on `device`, after the delivery it must make: nothing, the bare
    error of one failing element, or the group of several. A host array is copied back only when the launch succeeds, so
    the tensors are kept to read what the elements that did not fail wrote."""
    held = krn.tensor(values, device=device)
    arrays = tuple(krn.zeros(values.shape, dtype=dtype, device=device) for _ in range(outputs))
    if not failing:
        function[device](held, *arrays)
        device.sync()
    else:
        with pytest.raises(KernelErrorGroup if len(failing) > 1 else OverflowError):
            function[device](held, *arrays)
            device.sync()
    return tuple(array.numpy().astype(np.int64) for array in arrays)


@DEVICES
@pytest.mark.parametrize("failing", FAILING, ids=str)
@pytest.mark.parametrize(
    ("function", "shape", "reference"),
    [
        pytest.param(product_bound, SMALL, lambda x: x * 2 + 1, id="bound"),
        pytest.param(product_direct, SMALL, lambda x: x * 2 + 1, id="direct"),
        pytest.param(product_chain, SMALL, lambda x: x * 2 + 20, id="chain"),
        pytest.param(product_wide_tile, LARGE, lambda x: x * 2 + 1, id="wide_tile"),
    ],
)
def test_a_failed_product_stores_nothing_and_the_other_elements_keep_their_results(
    device: host.Device,
    function: krn.Kernel,
    shape: tuple[int, int],
    reference: Callable[[np.ndarray], np.ndarray],
    failing: tuple,
) -> None:
    values = small_values(shape, failing, 100, np.int8)
    want = wrapped(reference(values.astype(np.int64)), 8)
    for cell in failing:
        want[cell] = 0
    (got,) = run(function, device, values, T.i8, failing)
    np.testing.assert_array_equal(got, want, err_msg=f"{function.name} on {device.target.arch}, failing {failing}")


@DEVICES
@pytest.mark.parametrize("failing", FAILING, ids=str)
@pytest.mark.parametrize("function", [division_bound, division_direct], ids=lambda function: function.name)
def test_a_division_that_does_not_fit_stores_nothing_and_the_other_elements_keep_their_results(
    device: host.Device, function: krn.Kernel, failing: tuple
) -> None:
    values = small_values(SMALL, failing, INT_MIN, np.int32)
    want = wrapped(1 - values.astype(np.int64), 32)
    for cell in failing:
        want[cell] = 0
    (got,) = run(function, device, values, T.i32, failing)
    np.testing.assert_array_equal(got, want, err_msg=f"{function.name} on {device.target.arch}, failing {failing}")


@DEVICES
@pytest.mark.parametrize("failing", FAILING, ids=str)
def test_a_failed_element_keeps_what_a_loop_stored_before_its_check_and_is_held_back_in_every_later_round(
    device: host.Device, failing: tuple
) -> None:
    values = small_values(SMALL, failing, 100, np.int8)
    want_count = np.full(SMALL, ROUNDS, np.int64)
    want_product = wrapped(values.astype(np.int64) * 2, 8)
    for cell in failing:
        want_count[cell], want_product[cell] = 1, 0  # one round stored before the check failed, none after
    count, product = run(store_then_check_in_a_loop, device, values, T.i8, failing, outputs=2)
    err_msg = f"on {device.target.arch}, failing {failing}"
    np.testing.assert_array_equal(count, want_count, err_msg=f"the count {err_msg}")
    np.testing.assert_array_equal(product, want_product, err_msg=f"the product {err_msg}")


@DEVICES
@pytest.mark.parametrize("failing", FAILING, ids=str)
def test_a_failed_element_is_held_back_in_every_round_of_a_loop_whose_check_comes_first(
    device: host.Device, failing: tuple
) -> None:
    values = small_values(SMALL, failing, 100, np.int8)
    want = ROUNDS * wrapped(values.astype(np.int64) * 2, 8)
    for cell in failing:
        want[cell] = 0
    (got,) = run(check_then_store_in_a_loop, device, values, T.i8, failing)
    np.testing.assert_array_equal(got, want, err_msg=f"on {device.target.arch}, failing {failing}")
