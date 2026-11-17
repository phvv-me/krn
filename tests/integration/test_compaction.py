"""Stream compaction on every device `krn.devices()` lists: the elements below 0.5 are kept in their original order and
checked exactly against NumPy's boolean indexing. A kernel writes the predicate as flags, the public `Tensor.cumsum`
turns the flags into exclusive offsets, and a kernel writes each kept element at its offset. The sizes and layouts are
those of test_scan_layouts.py. The rows of a transposed (3, n) view are compacted whole. Keeping all or none checks an
empty output too. krn has no public compaction: this is the composition of its public scan with two kernels."""

import numpy as np
import pytest

import krn
from krn import Items, Matrix, Tensor, Vector, items, kernel
from krn import types as T
from krn.runtime.api import Device
from tests.integration.test_scan_layouts import LAYOUTS, SIZES, laid_out


@kernel
def flag_below_half(x: Vector[T.f32], flags: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        if x[i] < 0.5:
            flags[i] = 1
        else:
            flags[i] = 0


@kernel
def scatter_kept(x: Vector[T.f32], flags: Vector[T.i32], offsets: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        if flags[i] != 0:
            out[offsets[i]] = x[i]


@kernel
def flag_rows_below_half(x: Matrix[T.f32], flags: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        if x[i, 0] < 0.5:
            flags[i] = 1
        else:
            flags[i] = 0


@kernel
def scatter_kept_rows(x: Matrix[T.f32], flags: Vector[T.i32], offsets: Vector[T.i32], out: Matrix[T.f32]) -> None:
    for i in items(x.shape[0]):
        if flags[i] != 0:
            for j in range(x.shape[1]):
                out[offsets[i], j] = x[i, j]


def compact(device: Device, x: Tensor) -> np.ndarray:
    """The elements of the vector `x` below 0.5, in order, on `device`."""
    n = x.shape[0]
    flags = krn.empty(n, dtype=T.i32, device=device)
    flag_below_half[device](x, flags, launch=Items(n))
    inclusive = flags.cumsum(axis=0)
    out = krn.empty(int(inclusive.numpy()[-1]), dtype=T.f32, device=device)
    scatter_kept[device](x, flags, flags.cumsum(axis=0, exclusive=True), out, launch=Items(n))
    return out.numpy()


def compact_rows(device: Device, x: Tensor) -> np.ndarray:
    """The rows of the matrix `x` whose first element is below 0.5, whole and in order, on `device`."""
    n = x.shape[0]
    flags = krn.empty(n, dtype=T.i32, device=device)
    flag_rows_below_half[device](x, flags, launch=Items(n))
    inclusive = flags.cumsum(axis=0)
    out = krn.empty((int(inclusive.numpy()[-1]), x.shape[1]), dtype=T.f32, device=device)
    scatter_kept_rows[device](x, flags, flags.cumsum(axis=0, exclusive=True), out, launch=Items(n))
    return out.numpy()


@pytest.mark.parametrize("layout", LAYOUTS)
def test_compaction_keeps_the_values_below_half_in_order_at_the_shared_sizes_on_every_device(layout: str) -> None:
    rng = np.random.default_rng(301)
    for n in SIZES:
        values = rng.random(n, dtype=np.float32)
        want = values[values < 0.5]
        for device in krn.devices():
            got = compact(device, krn.tensor(laid_out(values, layout), device=device))
            assert np.array_equal(got, want), (device.target.arch, layout, n)


@pytest.mark.parametrize(("value", "kept"), [(0.25, "all"), (0.75, "none")])
def test_compaction_keeps_every_element_or_none_at_the_shared_sizes_on_every_device(value: float, kept: str) -> None:
    for n in SIZES:
        values = np.full(n, value, np.float32)
        want = values if kept == "all" else values[:0]
        for device in krn.devices():
            got = compact(device, krn.tensor(values, device=device))
            assert got.shape == want.shape and np.array_equal(got, want), (device.target.arch, kept, n)


def test_compaction_of_the_rows_of_a_transposed_view_keeps_whole_rows_in_order_on_every_device() -> None:
    rng = np.random.default_rng(303)
    for n in SIZES:
        a = rng.random((3, n), dtype=np.float32)
        want = a.T[a[0] < 0.5]
        for device in krn.devices():
            got = compact_rows(device, krn.tensor(a, device=device).transpose(1, 0))
            assert got.shape == want.shape and np.array_equal(got, want), (device.target.arch, n)
