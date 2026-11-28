from typing import overload

from ...frontend.declarations import intercepted_by_capture
from ...frontend.tensor import Tensor
from ...frontend.tile import Rank, Tile
from ...types.numbers.scalar import Scalar


@overload
def bitcast[U: Scalar](x: Scalar | int | float, dtype: type[U]) -> U: ...


@overload
def bitcast[U: Scalar, E: Scalar, D: Rank](x: Tile[E, D], dtype: type[U]) -> Tile[U, D]: ...


@overload
def bitcast[U: Scalar, E: Scalar, D: Rank](x: Tensor[E, D], dtype: type[U]) -> Tensor[U, D]: ...


def bitcast[U: Scalar, E: Scalar](x: E | int | float | Tile[E] | Tensor[E], dtype: type[U]) -> U | Tile[U] | Tensor[U]:
    """The bits of `x` read as `dtype`, of the same width; the value is not converted (see the module docstring)."""
    intercepted_by_capture("math.bitcast")
