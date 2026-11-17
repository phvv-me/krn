"""Integer arithmetic on every device `krn.devices()` lists, on scalars and on tiles. The plain operators wrap modulo
2**bits and match NumPy's wrapping results, and each `checked_*` form returns the same exact value in range and raises
OverflowError where its value leaves the type."""

import numpy as np
import pytest

import krn
from krn import Items, Matrix, Vector, block, items, kernel, math
from krn import types as T
from krn.errors import KernelErrorGroup
from krn.frontend.kernel import Kernel
from krn.runtime.api import Device


@kernel
def wrap_scalars(
    a: Vector[T.i32], b: Vector[T.i32], total: Vector[T.i32], product: Vector[T.i32], narrow: Vector[T.u8]
) -> None:
    for i in items(a.shape[0]):
        total[i] = a[i] + b[i]
        product[i] = a[i] * b[i]
        narrow[i] = T.u8(a[i])


@kernel
def wrap_tiles(
    a: Matrix[T.i32], b: Matrix[T.i32], total: Matrix[T.i32], product: Matrix[T.i32], narrow: Matrix[T.u8]
) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total[rows, cols] = a[rows, cols] + b[rows, cols]
    product[rows, cols] = a[rows, cols] * b[rows, cols]
    narrow[rows, cols] = a[rows, cols].to(T.u8)


@kernel
def sums_scalars(
    a: Vector[T.i32],
    b: Vector[T.i32],
    total: Vector[T.i32],
    difference: Vector[T.i32],
    product: Vector[T.i32],
    negation: Vector[T.i32],
) -> None:
    for i in items(a.shape[0]):
        total[i] = math.checked_add(a[i], b[i])
        difference[i] = math.checked_sub(a[i], b[i])
        product[i] = math.checked_mul(a[i], b[i])
        negation[i] = math.checked_neg(a[i])


@kernel
def shift_scalars(a: Vector[T.i32], k: Vector[T.i32], shifted: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        shifted[i] = math.checked_shl(a[i], k[i])


@kernel
def cast_scalars(s: Vector[T.i32], narrowed: Vector[T.u8]) -> None:
    for i in items(s.shape[0]):
        narrowed[i] = math.checked_cast(s[i], to=T.u8)


@kernel
def sums_tiles(
    a: Matrix[T.i32], b: Matrix[T.i32], total: Matrix[T.i32], difference: Matrix[T.i32], product: Matrix[T.i32]
) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total[rows, cols] = math.checked_add(a[rows, cols], b[rows, cols])
    difference[rows, cols] = math.checked_sub(a[rows, cols], b[rows, cols])
    product[rows, cols] = math.checked_mul(a[rows, cols], b[rows, cols])


@kernel
def negate_tiles(a: Matrix[T.i32], negation: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    negation[rows, cols] = math.checked_neg(a[rows, cols])


@kernel
def shift_tiles(a: Matrix[T.i32], k: Matrix[T.i32], shifted: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    shifted[rows, cols] = math.checked_shl(a[rows, cols], k[rows, cols])


@kernel
def cast_tiles(s: Matrix[T.i32], narrowed: Matrix[T.u8]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    narrowed[rows, cols] = math.checked_cast(s[rows, cols], to=T.u8)


def _in_range() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Four 5 by 250 operands whose every checked form stays in range: the block and the lanes are both ragged."""
    rng = np.random.default_rng(21)
    a = rng.integers(-1000, 1000, (5, 250), dtype=np.int32)
    b = rng.integers(-1000, 1000, (5, 250), dtype=np.int32)
    k = rng.integers(0, 8, (5, 250), dtype=np.int32)
    s = rng.integers(0, 200, (5, 250), dtype=np.int32)
    return a, b, k, s


# Each overflow sets the first lane's operands so that one checked form leaves its type. The other forms stay in range
# on that lane, so the launch fails only on the form named here.
OVERFLOWS: dict[str, tuple[int, int, int, int]] = {
    "add": (2**31 - 1, 1, 0, 7),
    "sub": (2**31 - 1, -1, 0, 7),
    "mul": (2**16, 2**16, 0, 7),
    "neg": (-(2**31), 0, 0, 7),
    "shl": (1, 0, 32, 7),
    "cast": (0, 0, 0, 300),
}


def _with_first_lane(operands: tuple[np.ndarray, ...], lane: tuple[int, ...]) -> tuple[np.ndarray, ...]:
    """The operands with their first element, [0, 0], set to `lane`."""
    for array, value in zip(operands, lane, strict=True):
        array[0, 0] = value
    return operands


def _run_flat(kernel_fn: Kernel[..., None], device: Device, *arrays: np.ndarray) -> None:
    """One launch of an elementwise kernel over flat arrays: one item per element."""
    kernel_fn[device](*arrays, launch=Items(arrays[0].size))


def _run_tiles(kernel_fn: Kernel[..., None], device: Device, *arrays: np.ndarray) -> None:
    """One launch of a tile kernel over 5 by 250 arrays, whose blocks cover them."""
    kernel_fn[device](*arrays)


def test_plain_add_sub_mul_and_narrowing_wrap_like_numpy_on_scalars_and_tiles_on_every_device() -> None:
    rng = np.random.default_rng(3)
    a = rng.integers(-(2**31), 2**31, (5, 250), dtype=np.int32)
    b = rng.integers(-(2**31), 2**31, (5, 250), dtype=np.int32)
    with np.errstate(over="ignore"):
        want_total, want_product = a + b, a * b
    want_narrow = a.astype(np.uint8)
    for device in krn.devices():
        total, product = np.zeros(a.size, np.int32), np.zeros(a.size, np.int32)
        narrow = np.zeros(a.size, np.uint8)
        _run_flat(wrap_scalars, device, a.ravel(), b.ravel(), total, product, narrow)
        np.testing.assert_array_equal(total, want_total.ravel())
        np.testing.assert_array_equal(product, want_product.ravel())
        np.testing.assert_array_equal(narrow, want_narrow.ravel())
        total, product = np.zeros((5, 250), np.int32), np.zeros((5, 250), np.int32)
        narrow = np.zeros((5, 250), np.uint8)
        _run_tiles(wrap_tiles, device, a, b, total, product, narrow)
        np.testing.assert_array_equal(total, want_total)
        np.testing.assert_array_equal(product, want_product)
        np.testing.assert_array_equal(narrow, want_narrow)


def _scalar_forms(device: Device, a: np.ndarray, b: np.ndarray, k: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, ...]:
    """The six checked forms of flat operands on `device`: sum, difference, product, negation, shift and narrowing."""
    n = a.size
    total, difference, product, negation, shifted = (np.zeros(n, np.int32) for _ in range(5))
    narrowed = np.zeros(n, np.uint8)
    _run_flat(sums_scalars, device, a, b, total, difference, product, negation)
    _run_flat(shift_scalars, device, a, k, shifted)
    _run_flat(cast_scalars, device, s, narrowed)
    return total, difference, product, negation, shifted, narrowed


def _tile_forms(device: Device, a: np.ndarray, b: np.ndarray, k: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, ...]:
    """The six checked forms of 5 by 250 operands on `device`, as `_scalar_forms`."""
    total, difference, product, negation, shifted = (np.zeros(a.shape, np.int32) for _ in range(5))
    narrowed = np.zeros(a.shape, np.uint8)
    _run_tiles(sums_tiles, device, a, b, total, difference, product)
    _run_tiles(negate_tiles, device, a, negation)
    _run_tiles(shift_tiles, device, a, k, shifted)
    _run_tiles(cast_tiles, device, s, narrowed)
    return total, difference, product, negation, shifted, narrowed


def test_each_checked_form_returns_the_exact_value_in_range_on_every_device() -> None:
    a, b, k, s = _in_range()
    with np.errstate(over="ignore"):
        want = (a + b, a - b, a * b, -a, a << k, s.astype(np.uint8))
    for device in krn.devices():
        for got, expected in zip(_scalar_forms(device, a.ravel(), b.ravel(), k.ravel(), s.ravel()), want, strict=True):
            np.testing.assert_array_equal(got, expected.ravel())
        for got, expected in zip(_tile_forms(device, a, b, k, s), want, strict=True):
            np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("form", list(OVERFLOWS))
def test_a_checked_form_raises_overflow_error_on_scalars_and_tiles_on_every_device(form: str) -> None:
    a, b, k, s = _with_first_lane(_in_range(), OVERFLOWS[form])
    for device in krn.devices():
        with pytest.raises((OverflowError, KernelErrorGroup)):
            _scalar_forms(device, a.ravel(), b.ravel(), k.ravel(), s.ravel())
        with pytest.raises((OverflowError, KernelErrorGroup)):
            _tile_forms(device, a, b, k, s)
