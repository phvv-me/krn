"""Device memory on every device `krn.devices()` lists: tensors of each dtype and rank round-trip through the device,
`zeros` and `empty` allocate with their shape, and queued launches run in order and publish on one `sync`."""

import numpy as np

import krn
from krn import Items, Matrix, Tiles, Vector, block, eye, full, items, kernel
from krn import types as T


@kernel
def add_one(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1


@kernel
def write_eye(out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 16)
    out[rows, cols] = eye(T.f32, 8, 16, 2)


@kernel
def add_shared_full(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 16)
    out[rows, cols] = full(T.f32, 2.5, 8, 16, space="shared") + x[rows, cols]


def test_an_eye_with_an_offset_and_a_filled_shared_tile_match_numpy_on_every_device() -> None:
    x = np.random.default_rng(9).standard_normal((8, 16)).astype(np.float32)
    for device in krn.devices():
        eyed = np.zeros((8, 16), np.float32)
        write_eye[device](eyed, launch=Tiles(eyed.shape, (8, 16)))
        np.testing.assert_array_equal(eyed, np.eye(8, 16, 2, dtype=np.float32))
        added = np.zeros_like(x)
        add_shared_full[device](x, added, launch=Tiles(x.shape, (8, 16)))
        np.testing.assert_array_equal(added, np.float32(2.5) + x)


def test_device_tensors_round_trip_each_dtype_and_rank_they_hold() -> None:
    rng = np.random.default_rng(7)
    arrays = [
        rng.standard_normal((3, 5)).astype(np.float32),
        rng.integers(0, 2**32, 7, dtype=np.uint32),
        rng.integers(-128, 128, (2, 2, 2), dtype=np.int8),
        rng.integers(0, 256, (4, 1), dtype=np.uint8),
        rng.integers(-(2**15), 2**15, 9, dtype=np.int16),
    ]
    for device in krn.devices():
        for array in arrays:
            np.testing.assert_array_equal(krn.tensor(array, device=device).numpy(), array)


def test_zeros_and_empty_allocate_on_the_device_with_their_shape() -> None:
    for device in krn.devices():
        np.testing.assert_array_equal(
            krn.zeros((3, 4), dtype=T.f32, device=device).numpy(), np.zeros((3, 4), np.float32)
        )
        assert krn.empty(17, dtype=T.u32, device=device).numpy().shape == (17,)


def test_queued_launches_run_in_order_and_one_sync_publishes_them_all() -> None:
    x = np.arange(1000, dtype=np.float32)
    for device in krn.devices():
        first, second = krn.zeros(1000, dtype=T.f32, device=device), krn.zeros(1000, dtype=T.f32, device=device)
        add_one(krn.tensor(x, device=device), first, launch=Items(1000))
        add_one(first, second, launch=Items(1000))
        device.sync()
        np.testing.assert_array_equal(second.numpy(), x + 2)
