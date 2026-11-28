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
