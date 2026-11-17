"""Tiles on every device `krn.devices()` lists: a 2 by 2 max pool and a quadrant mean over block tiles, and a transpose
through a shared-memory tile, each checked against NumPy."""

import numpy as np

import krn
from krn import Blocks, Const, Matrix, Tiles, block, kernel, shared_array, struct, thread
from krn import types as T


@struct
class Tiling:
    rows: Const[int] = 8
    cols: Const[int] = 256


@kernel
def max_pool(t: Tiling, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(t.rows // 2, t.cols // 2)
    in_rows, in_cols = block.tile(t.rows, t.cols)
    out[rows, cols] = x[in_rows, in_cols].max[2, 2]()


@kernel
def mean_halves(t: Tiling, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(2, 2)
    in_rows, in_cols = block.tile(t.rows, t.cols)
    out[rows, cols] = x[in_rows, in_cols].mean[0.5, 0.5]()


@kernel
def transpose_tile(a: Matrix[T.i32], out: Matrix[T.i32], row_words: Const[int]) -> None:
    tile = shared_array(T.i32, 8 * row_words)
    t = thread.index().x
    row = block.index().y * 8 + t // 8
    col = block.index().x * 8 + t % 8
    if row < a.shape[0] and col < a.shape[1]:
        tile[t // 8 * row_words + t % 8] = a[row, col]
    block.sync()
    out_row = block.index().x * 8 + t // 8
    out_col = block.index().y * 8 + t % 8
    if out_row < out.shape[0] and out_col < out.shape[1]:
        out[out_row, out_col] = tile[t % 8 * row_words + t // 8]


def test_a_two_by_two_max_pool_over_block_tiles_matches_numpy_on_every_device() -> None:
    source = np.random.default_rng(0).standard_normal((32, 512)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros((16, 256), np.float32)
        max_pool[device](Tiling(), source, out, launch=Tiles(source.shape, (8, 256)))
        np.testing.assert_array_equal(out, source.reshape(16, 2, 256, 2).max(axis=(1, 3)))


def test_a_quadrant_mean_of_a_small_matrix_is_summed_by_hand_on_every_device() -> None:
    small = np.array([[1, 5, 2, 0], [3, 4, 7, 8], [9, 1, 0, 2], [6, 2, 5, 3]], np.float32)
    for device in krn.devices():
        out = np.zeros((2, 2), np.float32)
        mean_halves[device](Tiling(rows=4, cols=4), small, out, launch=Tiles(small.shape, (4, 4)))
        np.testing.assert_array_equal(out, [[3.25, 4.25], [4.5, 2.5]])


def test_a_transpose_through_a_shared_tile_matches_numpy_on_every_device() -> None:
    a = np.arange(20 * 30, dtype=np.int32).reshape(20, 30) * np.int32(7) - np.int32(300)
    for device in krn.devices():
        out = np.zeros((30, 20), np.int32)
        transpose_tile[device](a, out, 8, launch=Blocks(-(-30 // 8), -(-20 // 8), threads=64))
        np.testing.assert_array_equal(out, a.T)
