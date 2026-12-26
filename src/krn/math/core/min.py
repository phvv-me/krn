import builtins
from typing import overload

from ..._internals.operation import same_as
from ...compiler.dtypes import HALF
from ...types.numbers.integer import Packed
from ...types.numbers.scalar import Ordered
from ._base import Rank, Target, Tile, compose, intercepted_by_capture, operation
from ._extremum import _extremum
from ._operand_sets import NUMBERS


@overload
def min[S: Ordered | Packed](a: S | float, b: S | float, *more: S | float) -> S: ...


@overload
def min[S: Ordered | Packed, D: Rank](a: Tile[S, D], b: Tile[S, D], *more: Tile[S, D]) -> Tile[S, D]: ...


@overload
def min[S: Ordered | Packed, D: Rank](a: Tile[S, D], b: S | float, *more: S | float) -> Tile[S, D]: ...


@overload
def min[S: Ordered | Packed, D: Rank](a: S | float, b: Tile[S, D], *more: Tile[S, D]) -> Tile[S, D]: ...


@overload
def min[S: Ordered | Packed](
    a: S | Tile[S] | float, b: S | Tile[S] | float, *more: S | Tile[S] | float
) -> S | Tile[S]: ...


@compose(_extremum("min"), Target, operands=NUMBERS | HALF)
@operation
def min[S: Ordered | Packed](a: S | Tile[S] | float, b: S | Tile[S] | float, *more: S | Tile[S] | float) -> S | Tile[S]:
    """Smallest of two or more operands, elementwise on tiles: per lane for packed words, NaN-propagating for floats.
    Inside a kernel the builtin `min` is the same operation; outside one it is Python's `min`."""
    intercepted_by_capture("math.min")


same_as(builtins.min, min)
