"""The three forms a derived delegate takes, each a kernel of one call so that a failure names its form: a method of a
tile, a method of a whole tensor in place, and a reduction property of a tile. A 5 by 250 matrix makes the block of four
rows and the 250 columns both ragged; a reduction keeps its rank, so it stores into a (5, 1) array."""

from krn import Matrix, block, kernel, zeros
from krn import types as T


@kernel
def tile_exp(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].exp()


@kernel
def tensor_exp_(x: Matrix[T.f32]) -> None:
    x.exp_()


@kernel
def tile_sum(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f32, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total
