from typing import overload

from ..._internals.operation import operation
from ...frontend.tensor import Tensor
from ...frontend.tile import Rank, Tile
from ...types.numbers.scalar import Scalar
from .where import where


@overload
def replace_ne[S: Scalar](x: S, threshold: S | float, value: S | float) -> S: ...


@overload
def replace_ne[S: Scalar, D: Rank, U: Rank](
    x: Tile[S, D], threshold: Tile[S, U] | S | float, value: Tile[S, U] | S | float
) -> Tile[S, D]: ...


@overload
def replace_ne[S: Scalar, D: Rank, U: Rank](
    x: Tensor[S, D], threshold: Tensor[S, U] | S | float, value: Tensor[S, U] | S | float
) -> Tensor[S, D]: ...


@operation
def replace_ne[X: Scalar](
    x: X | Tile[X] | Tensor[X],
    threshold: X | float | Tile[X] | Tensor[X],
    value: X | float | Tile[X] | Tensor[X],
) -> X | Tile[X] | Tensor[X]:
    """`value` where x != threshold, else x."""
    return where(x != threshold, value, x)
