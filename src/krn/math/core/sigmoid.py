from typing import overload

from ._base import Rank, Tensor, Tile, fp, operation
from .exp import exp


@overload
def sigmoid[F: fp](x: F) -> F: ...


@overload
def sigmoid[F: fp, D: Rank](x: Tile[F, D]) -> Tile[F, D]: ...


@overload
def sigmoid[F: fp, D: Rank](x: Tensor[F, D]) -> Tensor[F, D]: ...


@operation
def sigmoid[F: fp](
    x: F | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """1 / (1 + e^-x)."""
    return 1.0 / (1.0 + exp(-x))
