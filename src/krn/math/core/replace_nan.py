from typing import overload

from ..._internals.operation import operation
from ...frontend.tensor import Tensor
from ...frontend.tile import Rank, Tile
from ...types import cfp
from ...types.numbers.floating import fp
from .where import where


@overload
def replace_nan[S: fp | cfp](x: S, value: S | float) -> S: ...


@overload
def replace_nan[F: fp | cfp, D: Rank, U: Rank](x: Tile[F, D], value: Tile[F, U] | F | float) -> Tile[F, D]: ...


@overload
def replace_nan[F: fp | cfp, D: Rank, U: Rank](x: Tensor[F, D], value: Tensor[F, U] | F | float) -> Tensor[F, D]: ...


@operation
def replace_nan[F: fp | cfp](
    x: F | Tile[F] | Tensor[F],
    value: F | float | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """`value` where x is NaN, else x; a complex x is one where either part is."""
    return where(x != x, value, x)
