"""The operation forms called on a float scalar in a loop, on a Tile of a ragged 5 by 250 matrix, and `tanh` in place on
a whole Tensor: `tanh`, `atanh` and `copysign` are `@Unary` and `@Binary` operations, and `atan2` is a plain one. A
direct call with a whole Tensor argument is not lowered by capture for any operation, so no kernel here calls one.
Each kernel is one call, so a failure names it."""

from krn import Matrix, Vector, block, items, kernel, math
from krn import types as T


@kernel
def scalar_tanh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanh(x[i], method="precise")


@kernel
def tile_tanh(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.tanh(x[rows, cols], method="precise")


@kernel
def tensor_tanh(x: Matrix[T.f32]) -> None:
    x.tanh_()


@kernel
def scalar_atanh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.atanh(x[i])


@kernel
def tile_atanh(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.atanh(x[rows, cols])


@kernel
def scalar_copysign(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.copysign(x[i], y[i])


@kernel
def scalar_copysign_literal(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.copysign(-1.0, x[i])


@kernel
def tile_copysign(x: Matrix[T.f32], y: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.copysign(x[rows, cols], y[rows, cols])


@kernel
def tile_copysign_literal(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.copysign(x[rows, cols], -1.0)


@kernel
def scalar_atan2(y: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(y.shape[0]):
        out[i] = math.atan2(y[i], x[i])


@kernel
def tile_atan2(y: Matrix[T.f32], x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.atan2(y[rows, cols], x[rows, cols])
