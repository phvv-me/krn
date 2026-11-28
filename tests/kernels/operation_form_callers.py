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
