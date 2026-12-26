"""Keep the block shape: `softmax[1, 8]` normalizes each run of 8 columns, and `max` clamps a tile in place

`x[rows, cols].softmax[1, 8]()` makes every 8 consecutive elements of a row one normalized block, each with its own
maximum subtracted first, so the result keeps the tile's shape. The launch covers one tile shape, so the grid is
inferred from the tensor and the tile, with no `launch=`. The builtin `max(a, b)` takes a tile and a floor and writes
the tile back, so the clamp keeps the shape and runs in place too. The device is checked against float64 NumPy: each
softmax output is a ratio of 8 terms, each rounded once, so its tolerance is 8 units of float32 epsilon.

Milestone: 4
Topics: block templates, blockwise normalization, in-place updates, inferred launch geometry, shape-keeping templates
Needs: 115_language_chain_tile_methods_and_update_in_place
"""

import logging

import numpy as np

import krn
from krn import Matrix, block, kernel, math, struct
from krn import types as T

log = logging.getLogger("505_tiles_keep_the_block_shape")


@struct
class Tiling:
    rows: int = 8
    cols: int = 256


@kernel
def softmax_blocks(t: Tiling, x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    rows, cols = block.tile(t.rows, t.cols)
    y[rows, cols] = x[rows, cols].softmax[1, 8]()


@kernel
def floor_in_place(t: Tiling, x: Matrix[T.f32], floor: T.f32) -> None:
    rows, cols = block.tile(t.rows, t.cols)
    x[rows, cols] = math.max(x[rows, cols], floor)


def softmax(v: np.ndarray) -> np.ndarray:
    """The softmax over the last axis, in float64, with the maximum subtracted first."""
    e = np.exp(v - v.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    tolerance = 8 * np.finfo(np.float32).eps

    small = np.arange(8, dtype=np.float32).reshape(1, 8)
    y = np.zeros((1, 8), np.float32)
    softmax_blocks(Tiling(rows=1, cols=8), small, y)
    error = np.abs(y - softmax(small.astype(np.float64)).astype(np.float32)).max()
    assert error <= tolerance, f"max abs error {error:.3g} > {tolerance:.3g}"
    log.info("%s 1x8 input, one softmax block: max abs error %.3g <= %.3g", level, error, tolerance)

    rng = np.random.default_rng(0)
    source = rng.standard_normal((64, 512)).astype(np.float32)
    y = np.zeros((64, 512), np.float32)
    softmax_blocks(Tiling(), source, y)
    want = softmax(source.astype(np.float64).reshape(64, 64, 8)).reshape(64, 512).astype(np.float32)
    error = np.abs(y - want).max()
    assert error <= tolerance, f"max abs error {error:.3g} > {tolerance:.3g}"
    log.info("%s 64x512 input, 4096 normalized blocks: max abs error %.3g <= %.3g", level, error, tolerance)

    source = rng.standard_normal((32, 512)).astype(np.float32)
    x = source.copy()
    floor_in_place(Tiling(), x, 0.0)
    np.testing.assert_array_equal(x, np.maximum(source, np.float32(0.0)))
    log.info("%s 32x512 input, builtin max(a, b) clamps every tile in place, exact against numpy", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
