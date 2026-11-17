"""The tile softmax forms of tests/integration/test_tile_softmax.py, each a kernel of one call on a ragged 6 by 64
matrix: the axis form normalizes each row of a 4 by 64 tile, and the block form each 8 consecutive elements of it."""

from krn import Matrix, block, kernel
from krn import types as T


@kernel
def tile_softmax_row(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    out[rows, cols] = x[rows, cols].softmax(axis=1)


@kernel
def tile_softmax_blocks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    out[rows, cols] = x[rows, cols].softmax[1, 8]()
