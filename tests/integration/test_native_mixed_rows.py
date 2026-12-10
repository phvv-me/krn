import numpy as np

import krn
from krn import Blocks, Vector, grid, kernel
from krn import types as T
from krn._internals.operation import Group, collective, declaration, missing, native
from krn.compiler.dtypes import I32, sint
from krn.debug import capture
from krn.facts.targets import Apple

WIDTH = 32
FULL = 2 * WIDTH


@missing(instead="broadcast_lane takes an i32 value and an i16 lane, which only Apple prints")
@native(Apple, collective=True, air={(I32, sint(16)): "air.simd_broadcast.i32"})
@collective(Group.WARP)
@declaration
def broadcast_lane(value: T.i32, lane: T.i16 | int) -> T.i32:
    raise NotImplementedError("the printed name runs through its name")


@kernel
def broadcast_literal(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = broadcast_lane(x[i], 5)


@kernel
def broadcast_typed(x: Vector[T.i32], lanes: Vector[T.i16], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = broadcast_lane(x[i], lanes[i])


def _values(seed: int) -> np.ndarray:
    info = np.iinfo(np.int32)
    return np.random.default_rng(seed).integers(info.min, info.max, size=FULL, dtype=np.int32, endpoint=True)


def _broadcast(values: np.ndarray, lanes: np.ndarray) -> np.ndarray:
    """Each lane of each simdgroup holds the value of the lane that the simdgroup names."""
    return np.repeat(values.reshape(-1, WIDTH)[np.arange(FULL // WIDTH), lanes], WIDTH)


def test_a_literal_lane_broadcasts_lane_five_of_each_simdgroup_on_every_apple_device() -> None:
    x = _values(43)
    for device in krn.devices():
        with device:
            if not isinstance(device.target, Apple):
                continue
            assert "air.simd_broadcast.i32" in repr(capture(broadcast_literal, target=device.target).body), device
            out = np.zeros_like(x)
            broadcast_literal(x, out, launch=Blocks(1, threads=FULL))
            expected = _broadcast(x, np.full(FULL // WIDTH, 5))
            assert np.array_equal(out, expected), (device, out[:4], expected[:4])


def test_a_typed_i16_lane_broadcasts_the_lane_each_simdgroup_names_on_every_apple_device() -> None:
    x = _values(47)
    named = np.array([9, 27])
    lanes = np.repeat(named, WIDTH).astype(np.int16)
    for device in krn.devices():
        with device:
            if not isinstance(device.target, Apple):
                continue
            assert "air.simd_broadcast.i32" in repr(capture(broadcast_typed, target=device.target).body), device
            out = np.zeros_like(x)
            broadcast_typed(x, lanes, out, launch=Blocks(1, threads=FULL))
            expected = _broadcast(x, named)
            assert np.array_equal(out, expected), (device, out[:4], expected[:4])
