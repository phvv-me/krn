"""The three reproducibility modes of a float32 row sum, and of integer and sequential float32 sums under portable,
on every device `krn.devices()` lists.

- repeatable: the row sum repeats its bits across three launches, and each sum lies within the exact bound.
- native: the same row sum lies within the exact bound under two tile widths; no bits are claimed.
- portable: an integer row sum equals Python's wrapped integer sum under two tile widths and two batch splits; a
  float32 chain that adds one element at a time in column order equals NumPy's float32 addition in that order under
  two batch splits; a float32 reduction is refused by name, since the canonical reduction order (#reduce-canonical)
  is not built.

The bound: a sum of `terms` float32 values, in any order and rounding each addition to nearest, errs by at most
(terms - 1) * u / (1 - (terms - 1) * u) times the sum of their magnitudes, with u = 2**-24 (Higham, Theorem 4.2).
The test uses the looser (terms + 1) * u and compares in exact rationals (fractions.Fraction). A device that refuses
a kernel by name counts it as not run (tests.helpers.named_refusals); a float32 chain that a device refuses by name
is never a pass."""

from fractions import Fraction

import numpy as np
import pytest

import krn
from krn import Kernel, Matrix, Portable, Reproducibility, Tiles, Vector, block, configure, items, kernel, zeros
from krn import types as T
from krn.errors import TargetError
from krn.runtime.api import Device
from tests.helpers.named_refusals import checked, not_run, ran

COLUMNS = 32
ROWS = 64
BATCH_SPLITS = (1, 4)


@kernel
def float_row_sum_32(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 32)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def float_row_sum_64(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 64)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def int_row_sum_32(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(1, 32)
    total = zeros(T.i32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def int_row_sum_64(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(1, 64)
    total = zeros(T.i32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def sequential_row_sum(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        acc = T.f32(0.0)
        for j in range(x.shape[1]):
            acc = acc + x[i, j]
        out[i] = acc


def ragged_rows(seed: int) -> np.ndarray:
    """Standard normal float32 rows, each followed by zeros after a random length of 1 to 32 values."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((ROWS, COLUMNS)).astype(np.float32)
    lengths = rng.integers(1, COLUMNS + 1, ROWS)
    x[np.arange(COLUMNS) >= lengths[:, None]] = 0.0
    return x


def integer_rows(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(-(2**31), 2**31, (ROWS, COLUMNS), dtype=np.int64).astype(np.int32)


def wrapped_row_sums(x: np.ndarray) -> np.ndarray:
    """Python's integer sum of each row, wrapped to int32."""
    return np.array([(sum(int(value) for value in row) + 2**31) % 2**32 - 2**31 for row in x], np.int32)


def sequential_sum(x: np.ndarray) -> np.ndarray:
    """Each row summed left to right in float32: one IEEE addition per element, NumPy's add, not its reduction."""
    total = np.zeros(x.shape[0], np.float32)
    for column in x.T:
        total = total + column
    return total


def within_bound(row: np.ndarray, result: float, terms: int) -> bool:
    """Whether `result` lies within (terms + 1) * 2**-24 times sum(|row|) of the exact sum of `row`."""
    exact = sum((Fraction(float(value)) for value in row), Fraction(0))
    magnitude = sum((abs(Fraction(float(value))) for value in row), Fraction(0))
    return abs(Fraction(float(result)) - exact) <= Fraction(terms + 1, 2**24) * magnitude


def portable(device: Device) -> Portable:
    return Portable(targets=(device.target.arch,), dtypes=(T.f32,))


def row_sums(device: Device, kernel_fn: Kernel, x: np.ndarray, width: int) -> np.ndarray | None:
    """The row sums of `x` on `device` under the current mode, or None when the device refuses the kernel by name."""
    out = np.zeros((x.shape[0], 1), x.dtype)
    if not ran(device, lambda: kernel_fn[device](x, out, launch=Tiles(x.shape, (1, width)))):
        return None
    return out.reshape(-1)


def batched_row_sums(device: Device, kernel_fn: Kernel, x: np.ndarray, width: int, parts: int) -> np.ndarray | None:
    """The row sums of `x` launched as `parts` batches of rows, concatenated in row order."""
    pieces = [row_sums(device, kernel_fn, part, width) for part in np.array_split(x, parts)]
    if any(piece is None for piece in pieces):
        return None
    return np.concatenate([piece for piece in pieces if piece is not None])


def chain_sums(device: Device, x: np.ndarray, parts: int) -> np.ndarray:
    """The sequential float32 chain of `x`, launched as `parts` batches of rows."""
    pieces = []
    for part in np.array_split(x, parts):
        piece = np.zeros(part.shape[0], np.float32)
        sequential_row_sum[device](part, piece)
        pieces.append(piece)
    return np.concatenate(pieces)


def test_a_repeatable_float_row_sum_repeats_its_bits_and_stays_within_the_bound_on_every_device() -> None:
    x = ragged_rows(1)
    for device in krn.devices():
        with configure(reproducibility=Reproducibility.REPEATABLE):
            runs = [row_sums(device, float_row_sum_32, x, 32) for _ in range(3)]
        if any(run is None for run in runs):
            continue
        for run in runs[1:]:
            np.testing.assert_array_equal(run, runs[0], err_msg=f"repeatable bits on {device.target.arch}")
        reference = runs[0]
        assert reference is not None
        assert all(within_bound(x[i], reference[i], 32) for i in range(ROWS)), f"exact bound on {device.target.arch}"


def test_a_native_float_row_sum_stays_within_the_bound_under_both_tile_widths_on_every_device() -> None:
    x = ragged_rows(2)
    for device in krn.devices():
        with configure(reproducibility=Reproducibility.NATIVE):
            for kernel_fn, width in ((float_row_sum_32, 32), (float_row_sum_64, 64)):
                sums = row_sums(device, kernel_fn, x, width)
                if sums is None:
                    break
                assert all(within_bound(x[i], sums[i], width) for i in range(ROWS)), (
                    f"native bound on {device.target.arch} with tile {width}"
                )


def test_a_portable_integer_row_sum_is_bitwise_invariant_under_tile_width_and_batch_split_on_every_device() -> None:
    x = integer_rows(3)
    want = wrapped_row_sums(x)
    for device in krn.devices():
        with configure(reproducibility=Reproducibility.PORTABLE, portable=portable(device)):
            for kernel_fn, width in ((int_row_sum_32, 32), (int_row_sum_64, 64)):
                for parts in BATCH_SPLITS:
                    got = batched_row_sums(device, kernel_fn, x, width, parts)
                    if got is None:
                        break
                    np.testing.assert_array_equal(
                        got,
                        want,
                        err_msg=f"portable integer sums on {device.target.arch}, tile {width}, {parts} batches",
                    )


def test_a_portable_float_chain_is_bitwise_invariant_under_batch_split_or_refused_by_name_on_every_device() -> None:
    x = ragged_rows(4)
    want = sequential_sum(x)
    for device in krn.devices():
        try:
            with configure(reproducibility=Reproducibility.PORTABLE, portable=portable(device)):
                whole = chain_sums(device, x, 1)
                split = chain_sums(device, x, 4)
        except TargetError as error:
            assert f"not available on {device.target.arch}" in str(error), str(error)
            not_run(device, "portable float32 chain")
            continue
        checked(device)
        np.testing.assert_array_equal(whole, want, err_msg=f"portable chain on {device.target.arch}, one batch")
        np.testing.assert_array_equal(split, want, err_msg=f"portable chain on {device.target.arch}, four batches")


def test_a_portable_float_reduction_is_refused_by_name_on_every_device() -> None:
    x = ragged_rows(5)
    for device in krn.devices():
        with configure(reproducibility=Reproducibility.PORTABLE, portable=portable(device)):
            out = np.zeros((ROWS, 1), np.float32)
            try:
                float_row_sum_32[device](x, out, launch=Tiles(x.shape, (1, 32)))
            except TargetError as error:
                assert f"not available on {device.target.arch}" in str(error), str(error)
                not_run(device, "portable float32 reduction")
                continue
        pytest.fail(f"a portable float32 reduction ran on {device.target.arch}")
