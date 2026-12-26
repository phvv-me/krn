import numpy as np

import krn
from krn import Items, Kernel, Matrix, Vector, block, items, kernel, math
from krn import types as T
from krn.runtime.host import Device


@kernel
def sums_scalars(
    a: Vector[T.i32],
    b: Vector[T.i32],
    total: Vector[T.i32],
    difference: Vector[T.i32],
    product: Vector[T.i32],
    negation: Vector[T.i32],
) -> None:
    for i in items(a):
        total[i] = math.checked_add(a[i], b[i])
        difference[i] = math.checked_sub(a[i], b[i])
        product[i] = math.checked_mul(a[i], b[i])
        negation[i] = math.checked_neg(a[i])


@kernel
def shift_scalars(a: Vector[T.i32], k: Vector[T.i32], shifted: Vector[T.i32]) -> None:
    for i in items(a):
        shifted[i] = math.checked_shl(a[i], k[i])


@kernel
def cast_scalars(s: Vector[T.i32], narrowed: Vector[T.u8]) -> None:
    for i in items(s):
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


def _run_flat(kernel_fn: Kernel[..., None], device: Device, *arrays: np.ndarray) -> None:
    """One launch of an elementwise kernel over flat arrays: one item per element."""
    with device:
        kernel_fn(*arrays, launch=Items(arrays[0].size))


def _run_tiles(kernel_fn: Kernel[..., None], device: Device, *arrays: np.ndarray) -> None:
    """One launch of a tile kernel over 5 by 250 arrays, whose blocks cover them."""
    with device:
        kernel_fn(*arrays)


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
