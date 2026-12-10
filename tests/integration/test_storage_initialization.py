import numpy as np
import pytest

import krn
from krn import Matrix, Tiles, block, full, kernel
from krn import types as T
from krn.errors import ConstantOverflowError


@kernel
def add_one(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 16)
    out[rows, cols] = x[rows, cols] + 1


@kernel
def shared_fill_then_read(out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 16)
    tile = full(T.f32, 2.5, 8, 16, space="shared")
    block.sync()
    out[rows, cols] = tile + 1


@kernel
def register_fill_adds(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 16)
    out[rows, cols] = full(T.f32, 2.5, 8, 16) + x[rows, cols]


@kernel
def fill_integer_tile(out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 16)
    out[rows, cols] = full(T.i32, 2.5, 8, 16)


def test_a_global_tensor_filled_on_the_host_is_read_by_a_later_launch_on_every_device() -> None:
    for device in krn.devices():
        with device:
            filled = krn.full((8, 16), 2.5, dtype=T.f32, device=device)
            out = krn.zeros((8, 16), dtype=T.f32, device=device)
            add_one(filled, out, launch=Tiles((8, 16), (8, 16)))
            np.testing.assert_array_equal(out.numpy(), np.full((8, 16), 3.5, np.float32))


def test_a_shared_tile_filled_before_a_block_barrier_is_read_after_it_on_every_device() -> None:
    for device in krn.devices():
        with device:
            out = krn.zeros((8, 16), dtype=T.f32, device=device)
            shared_fill_then_read(out, launch=Tiles((8, 16), (8, 16)))
            np.testing.assert_array_equal(out.numpy(), np.full((8, 16), 3.5, np.float32))


def test_a_register_tile_filled_in_its_lane_adds_to_an_array_on_every_device() -> None:
    x = np.random.default_rng(3).standard_normal((8, 16)).astype(np.float32)
    for device in krn.devices():
        with device:
            out = krn.zeros((8, 16), dtype=T.f32, device=device)
            register_fill_adds(krn.tensor(x, device=device), out, launch=Tiles((8, 16), (8, 16)))
            np.testing.assert_array_equal(out.numpy(), x + np.float32(2.5))


def test_a_float_fill_of_an_integer_tile_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with device, pytest.raises(ConstantOverflowError, match=r"2\.5 is a float, and i32 takes an integer"):
            fill_integer_tile(krn.zeros((8, 16), dtype=T.i32, device=device), launch=Tiles((8, 16), (8, 16)))
