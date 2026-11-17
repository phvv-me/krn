"""`warp.exclusive_sum` on every Apple device `krn.devices()` lists, for integers of 8 to 32 bits. Lane `i` of a
simdgroup receives the wrapped sum of the lanes below it, and lane 0 receives 0. Full and partial simdgroups are exact
against NumPy; a partial one sums only the lanes it has."""

import numpy as np

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.facts.targets import Apple

FULL = 256  # eight full simdgroups on Apple
PARTIAL = 40  # one full simdgroup and one with eight lanes
SIMDGROUP = 32


@kernel
def scan_i8(x: Vector[T.i8], out: Vector[T.i8]) -> None:
    i = grid.thread_rank()
    out[i] = warp.exclusive_sum(x[i])


@kernel
def scan_u8(x: Vector[T.u8], out: Vector[T.u8]) -> None:
    i = grid.thread_rank()
    out[i] = warp.exclusive_sum(x[i])


@kernel
def scan_i16(x: Vector[T.i16], out: Vector[T.i16]) -> None:
    i = grid.thread_rank()
    out[i] = warp.exclusive_sum(x[i])


@kernel
def scan_u16(x: Vector[T.u16], out: Vector[T.u16]) -> None:
    i = grid.thread_rank()
    out[i] = warp.exclusive_sum(x[i])


@kernel
def scan_i32(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.exclusive_sum(x[i])


@kernel
def scan_u32(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.exclusive_sum(x[i])


CASES = (
    (scan_i8, np.int8),
    (scan_u8, np.uint8),
    (scan_i16, np.int16),
    (scan_u16, np.uint16),
    (scan_i32, np.int32),
    (scan_u32, np.uint32),
)


def _exclusive_within_simdgroups(values: np.ndarray, dtype: type[np.generic]) -> np.ndarray:
    """Each lane's sum of the lanes below it in its simdgroup, wrapped at `dtype`, and 0 in each simdgroup's lane 0."""
    out = np.zeros(values.size, dtype)
    for start in range(0, values.size, SIMDGROUP):
        group = values[start : start + SIMDGROUP]
        out[start + 1 : start + group.size] = np.cumsum(group[:-1], dtype=dtype)
    return out


def test_warp_exclusive_sum_is_exact_at_each_integer_width_over_full_simdgroups_on_every_apple_device() -> None:
    rng = np.random.default_rng(73)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        for fn, dtype in CASES:
            info = np.iinfo(dtype)
            values = rng.integers(info.min, info.max, size=FULL, dtype=dtype, endpoint=True)
            out = np.zeros(FULL, dtype)
            fn[device](values, out, launch=Blocks(1, threads=FULL))
            assert np.array_equal(out, _exclusive_within_simdgroups(values, dtype)), (device, dtype, out[:4])


def test_warp_exclusive_sum_counts_only_the_lanes_a_partial_simdgroup_has_on_every_apple_device() -> None:
    rng = np.random.default_rng(79)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        for fn, dtype in CASES:
            info = np.iinfo(dtype)
            values = rng.integers(info.min, info.max, size=PARTIAL, dtype=dtype, endpoint=True)
            out = np.zeros(PARTIAL, dtype)
            fn[device](values, out, launch=Blocks(1, threads=PARTIAL))
            assert np.array_equal(out, _exclusive_within_simdgroups(values, dtype)), (device, dtype, out[32:])
