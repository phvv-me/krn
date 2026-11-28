"""A tile slice past the edge of its tensor is masked, on every CPU device: its lanes past the edge read zero and store
nothing, so the slice raises nothing, and a store never writes past the extent of its output. The CPU checks scalar
element accesses (test_cpu_index_checks.py), and the tile slices are checked by this contract instead. The inputs and
outputs are views of larger buffers whose tails hold a sentinel, so a read past the edge that reached memory, or a store
past it, would show in the result or in the tail."""

import numpy as np
import pytest

import krn
from krn import Matrix, Tiles, block, kernel
from krn import types as T
from krn.runtime.host import Device

SENTINEL = np.float32(1.0e6)
TAIL = 16


@kernel
def tile_copy(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = x[rows, cols]


@kernel
def tile_row_sums(x: Matrix[T.f32], sums: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    sums[rows, slice(0, 1)] = x[rows, cols].sum(axis=1, keepdims=True)


def _cpu_devices() -> list[Device]:
    found = [device for device in krn.devices() if device.target.vendor == "cpu"]
    if not found:
        pytest.skip("the host CPU is not a listed device here")
    return found


def _backed(values: np.ndarray) -> np.ndarray:
    """A flat float32 buffer holding `values` first and the sentinel in its tail."""
    flat = np.full(values.size + TAIL, SENTINEL, np.float32)
    flat[: values.size] = values.ravel()
    return flat


def test_a_tile_slice_past_the_edge_stores_only_its_valid_lanes_on_every_cpu_device() -> None:
    values = np.arange(1, 31, dtype=np.float32).reshape(5, 6)
    for device in _cpu_devices():
        out_flat = _backed(np.zeros((5, 6), np.float32))
        out = out_flat[:30].reshape(5, 6)
        tile_copy[device](values, out, launch=Tiles(out.shape, (4, 8)))
        np.testing.assert_array_equal(out, values)
        np.testing.assert_array_equal(out_flat[30:], np.full(TAIL, SENTINEL, np.float32))


def test_a_tile_slice_past_the_edge_reads_zero_for_its_lanes_beyond_the_extent_on_every_cpu_device() -> None:
    values = np.arange(1, 31, dtype=np.float32).reshape(5, 6)
    for device in _cpu_devices():
        buf = _backed(values)
        x = buf[:30].reshape(5, 6)
        sums = np.zeros((5, 1), np.float32)
        tile_row_sums[device](x, sums, launch=Tiles(x.shape, (4, 8)))
        np.testing.assert_array_equal(sums[:, 0], values.sum(axis=1))
        np.testing.assert_array_equal(buf[30:], np.full(TAIL, SENTINEL, np.float32))
