import numpy as np
import pytest

import krn
from krn import Blocks, Kernel, Matrix, Tiles, Vector, block, kernel
from krn import types as T


@kernel
def tile_copy(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = x[rows, cols]


@kernel
def chunk_copy(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    chunk = block.tile(4)
    out[chunk] = x[chunk]


@kernel
def tuple_row_tile(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 8)
    out[rows, cols] = x[rows, cols]


@kernel
def named_row_tile(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows = block.tile(4)
    out[rows, slice(0, 8)] = x[rows, slice(0, 8)]


def test_a_two_size_tile_copies_a_ragged_matrix_on_every_device() -> None:
    values = np.arange(1, 31, dtype=np.float32).reshape(5, 6)
    for device in krn.devices():
        with device:
            out = np.zeros((5, 6), np.float32)
            tile_copy(values, out, launch=Tiles(out.shape, (4, 8)))
            np.testing.assert_array_equal(out, values, err_msg=str(device))


def test_a_one_size_tile_on_a_vector_copies_its_ragged_tail_on_every_device() -> None:
    values = np.arange(1, 11, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros(10, np.float32)
            chunk_copy(values, out, launch=Tiles(out.shape, (4,)))
            np.testing.assert_array_equal(out, values, err_msg=str(device))


@kernel
def row_of_block(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    row = block.index().y
    out[row] = x[row]


@pytest.mark.parametrize("kernel_fn", [tuple_row_tile, named_row_tile], ids=["unpacked", "named"])
def test_a_one_size_tile_on_an_earlier_axis_is_refused_by_name_at_launch_on_every_device(kernel_fn: Kernel) -> None:
    values = np.arange(1, 31, dtype=np.float32).reshape(5, 6)
    for device in krn.devices():
        with device:
            out = np.zeros((5, 6), np.float32)
            with pytest.raises(ValueError, match=r"does not use grid axis y, but the launch has 2 blocks along it"):
                kernel_fn(values, out, launch=Tiles(out.shape, (4, 8)))


def test_a_kernel_that_reads_its_block_row_runs_one_block_per_row_on_every_device() -> None:
    values = np.arange(1, 6, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros(5, np.float32)
            row_of_block(values, out, launch=Blocks(1, 5, threads=1))
            np.testing.assert_array_equal(out, values, err_msg=str(device))


def test_a_tile_grid_longer_than_a_gpu_launches_along_y_copies_every_row_on_every_device() -> None:
    values = np.arange(300_000 * 6, dtype=np.float32).reshape(300_000, 6)
    for device in krn.devices():
        with device:
            out = np.zeros_like(values)
            tile_copy(values, out, launch=Tiles(out.shape, (4, 8)))
            np.testing.assert_array_equal(out, values, err_msg=str(device))


def test_a_block_row_past_a_gpu_y_limit_reads_its_own_row_on_every_device() -> None:
    values = np.arange(70_000, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros_like(values)
            row_of_block(values, out, launch=Blocks(1, 70_000, threads=1))
            np.testing.assert_array_equal(out, values, err_msg=str(device))
