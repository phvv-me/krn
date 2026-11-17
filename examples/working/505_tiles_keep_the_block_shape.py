"""Keep the block shape: `softmax[1, 8]` normalizes each run of 8 columns, and `map_[2, 2]` centers blocks in place

`x[rows, cols].softmax[1, 8]()` makes every 8 consecutive elements of a row one normalized block, each with its own
maximum subtracted first, so the result keeps the tile's shape. `map_[2, 2](f)` applies a user function to each 2 by 2
block and writes the result back over the block it read, so no second buffer is needed. The launch covers one tile
shape, so the grid is inferred from the tensor and the tile, with no `launch=`. The builtin `max(a, b)` takes a tile and
a floor and writes the tile back, so the clamp keeps the shape and runs in place too. The device is checked
against float64 NumPy: each softmax output is a ratio of 8 terms, each rounded once, so its tolerance is 8 units of
float32 epsilon, and each centered block has two mean steps over four terms, so it is checked at 8 units of float32
epsilon times the largest input.

Milestone: 4
Topics: block templates, blockwise normalization, in-place updates, inferred launch geometry, shape-keeping templates
Needs: 115_language_chain_tile_methods_and_update_in_place
"""

import logging

import numpy as np

import krn
from krn import Const, Matrix, block, kernel, math, struct
from krn import types as T

log = logging.getLogger("505_tiles_keep_the_block_shape")


@struct
class Tiling:
    rows: Const[int] = 8
    cols: Const[int] = 256


@kernel
def softmax_blocks(t: Tiling, x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    rows, cols = block.tile(t.rows, t.cols)
    y[rows, cols] = x[rows, cols].softmax[1, 8]()


@kernel
def center_blocks(t: Tiling, x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(t.rows, t.cols)
    x[rows, cols].map_[2, 2](lambda b: b - b.mean(axis=1, keepdims=True).mean(axis=0, keepdims=True))


@kernel
def floor_in_place(t: Tiling, x: Matrix[T.f32], floor: T.f32) -> None:
    rows, cols = block.tile(t.rows, t.cols)
    x[rows, cols] = math.max(x[rows, cols], floor)


def softmax(v: np.ndarray) -> np.ndarray:
    """The softmax over the last axis, in float64, with the maximum subtracted first."""
    e = np.exp(v - v.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def center(a: np.ndarray) -> np.ndarray:
    """Each 2 by 2 block of `a` minus its mean, in float64, with the blocks read in row-major order."""
    blocks = a.astype(np.float64).reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2)
    return (blocks - blocks.mean(axis=(1, 3), keepdims=True)).reshape(a.shape)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    tolerance = 8 * np.finfo(np.float32).eps

    small = np.arange(8, dtype=np.float32).reshape(1, 8)
    y = np.zeros((1, 8), np.float32)
    softmax_blocks[device](Tiling(rows=1, cols=8), small, y)
    error = np.abs(y - softmax(small.astype(np.float64)).astype(np.float32)).max()
    assert error <= tolerance, f"max abs error {error:.3g} > {tolerance:.3g}"
    log.info("%s 1x8 input, one softmax block: max abs error %.3g <= %.3g", level, error, tolerance)

    rng = np.random.default_rng(0)  # seed 0; 16 tiles of 8 by 256 hold 4096 blocks
    source = rng.standard_normal((64, 512)).astype(np.float32)
    y = np.zeros((64, 512), np.float32)
    softmax_blocks[device](Tiling(), source, y)
    want = softmax(source.astype(np.float64).reshape(64, 64, 8)).reshape(64, 512).astype(np.float32)
    error = np.abs(y - want).max()
    assert error <= tolerance, f"max abs error {error:.3g} > {tolerance:.3g}"
    log.info("%s 64x512 input, 4096 normalized blocks: max abs error %.3g <= %.3g", level, error, tolerance)

    small = np.arange(16, dtype=np.float32).reshape(4, 4)
    x = small.copy()  # the centering writes the array it is given, so the reference keeps the input
    center_blocks[device](Tiling(rows=4, cols=4), x)
    np.testing.assert_allclose(x[:2, :2], [[-2.5, -1.5], [1.5, 2.5]], rtol=0, atol=0)  # block (0, 0) by hand
    np.testing.assert_allclose(x, center(small), rtol=0, atol=1e-6)
    log.info("%s 4x4 input, blocks centered in place, top-left block %s", level, x[:2, :2].tolist())

    source = rng.standard_normal((32, 512)).astype(np.float32)  # seed 0; 8 tiles of 8 by 256, cut into 4096 blocks
    x = source.copy()
    center_blocks[device](Tiling(), x)
    error = np.abs(x - center(source)).max()
    tolerance = 8 * np.finfo(np.float32).eps * np.abs(source).max()  # two mean steps over 4 terms, then a subtraction
    assert error <= tolerance, f"max abs error {error:.3g} > {tolerance:.3g}"
    log.info("%s 32x512 input, 4096 centered 2 by 2 blocks: max abs error %.3g <= %.3g", level, error, tolerance)

    x = source.copy()
    floor_in_place[device](Tiling(), x, 0.0)
    np.testing.assert_array_equal(x, np.maximum(source, np.float32(0.0)))
    log.info("%s 32x512 input, builtin max(a, b) clamps every tile in place, exact against numpy", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
