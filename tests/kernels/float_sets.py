"""Kernels whose tile results are declared with an abstract number set: `Tile[FloatingPoint, L[2]]` admits any float
element type the body makes, and an integer body is refused by name against it."""

from krn import Matrix, Tile, block, kernel
from krn import types as T
from krn.types import FloatingPoint, L


@kernel
def doubled(t: Tile[T.f32, L[2]]) -> Tile[FloatingPoint, L[2]]:
    return t * 2.0


@kernel
def integer_result(t: Tile[T.i32, L[2]]) -> Tile[FloatingPoint, L[2]]:
    return t + 1


@kernel
def entry(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 4)
    out[rows, cols] = doubled(x[rows, cols])


@kernel
def entry_integer(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 4)
    out[rows, cols] = integer_result(x[rows, cols])


@kernel
def doubled64(t: Tile[T.f64, L[2]]) -> Tile[FloatingPoint, L[2]]:
    return t * 2.0


@kernel
def entry64(x: Matrix[T.f64], out: Matrix[T.f64]) -> None:
    rows, cols = block.tile(4), slice(0, 4)
    out[rows, cols] = doubled64(x[rows, cols])
