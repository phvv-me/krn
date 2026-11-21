from typing import overload

from ..._internals.operation import operation
from ...frontend.tensor import Tensor
from ...frontend.tile import Rank, Tile
from ...types.numbers.scalar import Ordered
from .where import where


@overload
def clip[S: Ordered](x: S, low: S | float, high: S | float) -> S: ...


@overload
def clip[S: Ordered, D: Rank](x: Tile[S, D], low: S | float, high: S | float) -> Tile[S, D]: ...


@overload
def clip[S: Ordered, D: Rank](x: Tensor[S, D], low: S | float, high: S | float) -> Tensor[S, D]: ...


@operation
def clip[X: Ordered](x: X | Tile[X] | Tensor[X], low: X | float, high: X | float) -> X | Tile[X] | Tensor[X]:
    """Limit each element to [low, high]; a NaN passes through."""
    return where(x < low, low, where(x > high, high, x))
