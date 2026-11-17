"""The element, rank and format parameters of Tile, Tensor and FloatingPoint are invariant, so each function below must
be one checker error: a rank, a float format and a product operand never widen. pyproject excludes this file from the
gate, so the checkers run on it alone to show the rejections.
"""

from typing import Literal

from krn import Matrix, Tensor, Tile, Vector
from krn import types as T
from krn.types.numbers.floating import fp, ieee


def takes_matrix(x: Matrix[T.f32]) -> None: ...


def vector_as_matrix(x: Vector[T.f32]) -> None:
    takes_matrix(x)


def takes_tile(x: Tile[T.f32, T.L[2]]) -> None: ...


def tile_rank_one(x: Tile[T.f32, T.L[1]]) -> None:
    takes_tile(x)


def takes_tensor(x: Tensor[T.f32, T.L[2]]) -> None: ...


def tensor_rank_one(x: Tensor[T.f32, T.L[1]]) -> None:
    takes_tensor(x)


def takes_format(x: fp[Literal[8], int, ieee]) -> None: ...


def format_literal_mantissa(x: fp[Literal[8], Literal[23], ieee]) -> None:
    takes_format(x)


def takes_float16_vector(x: Vector[T.f16]) -> None: ...


def vector_element_type(x: Vector[T.f32]) -> None:
    takes_float16_vector(x)


def matmul_vector_operand(a: Tile[T.f32, T.L[1]], b: Tile[T.f32, T.L[2]]) -> None:
    a @ b


def matmul_widened_rank(a: Tile[T.f32, T.L[2]], b: Tile[T.f32, T.L[1] | T.L[2]]) -> None:
    a @ b
