"""Portable reproducibility is invariant under tiling and layout, and commutes bitwise, on every device `krn.devices()`
lists. Integer sums are exact, so every tile width and every layout of the same rows must give the bits of Python's
integer sum wrapped to the type. A float sum under portable is refused by name on a target that cannot repeat its bits
(Apple flushes float32 subnormals), and that launch counts as not run; its bitwise invariance is a card-ready case. The
reference is Python's integers, which share no code with the kernel."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

import krn
from krn import Matrix, Portable, Reproducibility, Tiles, block, configure, kernel, zeros
from krn import types as T
from krn.errors import TargetError
from krn.runtime.api import Device
from tests.helpers.named_refusals import checked, not_run

COLUMNS = 32  # every row fits one tile of 32 or of 64 columns, so the two tilings sum the same row in two orders


@kernel
def row_sum_32(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(1, 32)
    total = zeros(T.i32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_64(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(1, 64)
    total = zeros(T.i32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def pair_sums(a: Matrix[T.i32], b: Matrix[T.i32], forward: Matrix[T.i32], backward: Matrix[T.i32]) -> None:
    rows, cols = block.tile(1, 32)
    forward[rows, cols] = a[rows, cols] + b[rows, cols]
    backward[rows, cols] = b[rows, cols] + a[rows, cols]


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


def _portable(device: Device) -> Portable:
    return Portable(targets=(device.target.arch,), dtypes=(T.f32,))


def _wrapped_row_sums(rows: np.ndarray) -> np.ndarray:
    """Python's integer sum of each row, wrapped to int32: the bits every tiling and layout must reproduce."""
    sums = [sum(int(value) for value in row) for row in rows]
    return np.array([(total + 2**31) % 2**32 - 2**31 for total in sums], np.int32)


def _rows(seed: int, count: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(-(2**31), 2**31, (count, COLUMNS), dtype=np.int64).astype(np.int32)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**31 - 1), st.integers(1, 40))
def test_portable_integer_row_sums_are_invariant_under_tiling_and_layout_on_every_device(seed: int, count: int) -> None:
    rows = _rows(seed, count)
    want = _wrapped_row_sums(rows)
    layouts = (np.ascontiguousarray(rows), np.asfortranarray(rows))
    for device in krn.devices():
        with configure(reproducibility=Reproducibility.PORTABLE, portable=_portable(device)):
            for kernel_fn in (row_sum_32, row_sum_64):
                for layout in layouts:
                    out = np.zeros((count, 1), np.int32)
                    kernel_fn[device](layout, out, launch=Tiles((count, COLUMNS), (1, COLUMNS)))
                    np.testing.assert_array_equal(out.reshape(-1), want, err_msg=f"{kernel_fn.name} on {device}")
        checked(device)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**31 - 1), st.integers(1, 40))
def test_portable_integer_sums_commute_bitwise_on_every_device(seed: int, count: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.integers(-(2**31), 2**31, (count, COLUMNS), dtype=np.int64).astype(np.int32)
    b = rng.integers(-(2**31), 2**31, (count, COLUMNS), dtype=np.int64).astype(np.int32)
    for device in krn.devices():
        forward, backward = np.zeros_like(a), np.zeros_like(a)
        with configure(reproducibility=Reproducibility.PORTABLE, portable=_portable(device)):
            pair_sums[device](a, b, forward, backward, launch=Tiles(a.shape, (1, COLUMNS)))
        np.testing.assert_array_equal(forward, backward, err_msg=f"a + b against b + a on {device}")


def test_a_portable_float_sum_is_bitwise_invariant_under_tiling_or_refused_by_name_on_every_device() -> None:
    x = np.random.default_rng(7).standard_normal((4, COLUMNS)).astype(np.float32)
    for device in krn.devices():
        sums = []
        with configure(reproducibility=Reproducibility.PORTABLE, portable=_portable(device)):
            for kernel_fn in (float_row_sum_32, float_row_sum_64):
                out = np.zeros((4, 1), np.float32)
                try:
                    kernel_fn[device](x, out, launch=Tiles(x.shape, (1, COLUMNS)))
                except TargetError as error:
                    message = str(error)
                    assert f"not available on {device.target.arch}" in message, message
                    not_run(device, "portable float32")
                    break
                sums.append(out)
            else:
                checked(device)
                np.testing.assert_array_equal(sums[0], sums[1], err_msg=f"float32 tilings on {device}")
