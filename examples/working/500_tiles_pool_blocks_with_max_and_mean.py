"""Pool blocks with `x[...].max[2, 2]()`, `.mean[0.5, 0.5]()` and a rank-3 window, one launched block per input tile

A subscript after a named operation gives the block it works on. A launched block reads one tile of the input,
`block.tile(t.rows, t.cols)`, and writes its pooled part, so the output tile is the input tile divided by the window. A
maximum rounds nothing, so the device must equal NumPy's reshape-and-max bit for bit. A mean adds 512 terms in float32
and rounds the result, so it is checked against a float64 NumPy mean with a tolerance of 512 units of float32 epsilon
times the largest input. A block size may be a fraction of the tile's own extent: `0.5` on an 8 by 256 tile is a 4 by
128 block, resolved at capture, so a fraction that is not whole is refused before any device work. The rank-3 tensor
keeps its depth whole in every block and pools 2 by 2 by 2 windows.

Milestone: 4
Topics: block templates, max pooling, average pooling, rank-3 tensors, fractional block sizes, exact fit
Needs: 115_language_chain_tile_methods_and_update_in_place
"""

import logging

import numpy as np

import krn
from krn import Const, Matrix, Tensor, Tiles, block, kernel, struct
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError

log = logging.getLogger("500_tiles_pool_blocks_with_max_and_mean")


@struct
class Tiling:
    depth: Const[int] = 4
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
def pool_rank3(t: Tiling, x: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    rows, cols = block.tile(t.rows // 2, t.cols // 2)
    in_rows, in_cols = block.tile(t.rows, t.cols)
    out[0 : t.depth // 2, rows, cols] = x[0 : t.depth, in_rows, in_cols].max[2, 2, 2]()


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    small = np.array([[1, 5, 2, 0], [3, 4, 7, 8], [9, 1, 0, 2], [6, 2, 5, 3]], np.float32)
    t = Tiling(rows=4, cols=4)
    out = np.zeros((2, 2), np.float32)
    max_pool[device](t, small, out, launch=Tiles(small.shape, (t.rows, t.cols)))
    np.testing.assert_array_equal(out, [[5, 8], [9, 5]])  # the four 2 by 2 blocks, read off by hand
    log.info("%s 4x4 input, 2x2 maxima: %s", level, out.tolist())

    rng = np.random.default_rng(0)
    source = rng.standard_normal((32, 512)).astype(np.float32)  # seed 0; 8 blocks of 8 by 256
    t = Tiling()
    out = np.zeros((16, 256), np.float32)
    max_pool[device](t, source, out, launch=Tiles(source.shape, (t.rows, t.cols)))
    np.testing.assert_array_equal(out, source.reshape(16, 2, 256, 2).max(axis=(1, 3)))
    log.info("%s 32x512 input, 16x256 maxima over 8 blocks agree with numpy bit for bit", level)

    t = Tiling(rows=4, cols=4)
    out = np.zeros((2, 2), np.float32)
    mean_halves[device](t, small, out, launch=Tiles(small.shape, (t.rows, t.cols)))
    np.testing.assert_array_equal(out, [[3.25, 4.25], [4.5, 2.5]])  # four quadrants, summed by hand
    log.info("%s 4x4 input, quadrant means: %s", level, out.tolist())

    source = rng.standard_normal((32, 512)).astype(np.float32)  # seed 0; 8 blocks of 8 by 256, each giving 2 by 2
    t = Tiling()
    out = np.zeros((8, 4), np.float32)
    mean_halves[device](t, source, out, launch=Tiles(source.shape, (t.rows, t.cols)))
    want = source.astype(np.float64).reshape(8, 4, 4, 128).mean(axis=(1, 3))
    tolerance = 512 * np.finfo(np.float32).eps * np.abs(source).max()  # 512 terms per mean, each rounded once
    error = np.abs(out - want).max()
    assert error <= tolerance, f"max abs error {error:.3g} > {tolerance:.3g}"
    log.info("%s 32x512 input, 8x4 means: max abs error %.3g <= %.3g", level, error, tolerance)

    small3 = np.arange(32, dtype=np.float32).reshape(2, 4, 4)
    t = Tiling(depth=2, rows=4, cols=4)
    out = np.zeros((1, 2, 2), np.float32)
    pool_rank3[device](t, small3, out, launch=Tiles(small3.shape, (t.depth, t.rows, t.cols)))
    # the largest entry of the window at (r, c) is its far corner (1, 2r+1, 2c+1), which holds 21 + 8r + 2c
    np.testing.assert_array_equal(out, [[[21, 23], [29, 31]]])
    log.info("%s 2x4x4 input, 1x2x2 maxima: %s", level, out.tolist())

    source3 = rng.standard_normal((4, 16, 16)).astype(np.float32)  # seed 0; 4 blocks of 4 by 8 by 8
    t = Tiling(depth=4, rows=8, cols=8)
    out = np.zeros((2, 8, 8), np.float32)
    pool_rank3[device](t, source3, out, launch=Tiles(source3.shape, (t.depth, t.rows, t.cols)))
    np.testing.assert_array_equal(out, source3.reshape(2, 2, 8, 2, 8, 2).max(axis=(1, 3, 5)))
    log.info("%s 4x16x16 input, 2x8x8 maxima over 4 blocks agree with numpy bit for bit", level)

    try:
        capture(mean_halves, consts={"t": {"rows": 9, "cols": 8}}, target=device.target)
    except CaptureError as refusal:
        assert "1/2 of 9 is not a whole block on axis 0" in str(refusal), str(refusal)
        log.info("%s 9-row tile refused before launch: 1/2 of 9 is not a whole block on axis 0", level)
    else:
        raise AssertionError("expected CaptureError: half of 9 rows is not a whole block")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
