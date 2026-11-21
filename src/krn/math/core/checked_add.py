from typing import overload

from ..._internals.operation import compose, operation
from ...compiler.dtypes import INTEGERS
from ...compiler.ir import Op
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tile import Rank, Tile
from ...types.numbers.integer import Integer
from ._exact import _exact


@overload
def checked_add[I: Integer](a: I, b: I | int) -> I: ...


@overload
def checked_add[I: Integer, D: Rank](a: Tile[I, D], b: Tile[I, D]) -> Tile[I, D]: ...


@overload
def checked_add[I: Integer, D: Rank](a: Tile[I, D], b: I | int) -> Tile[I, D]: ...


@compose(_exact("checked_add", Op.ADD), Target, operands=INTEGERS)
@operation
def checked_add[I: Integer](a: I | Tile[I], b: I | int | Tile[I]) -> I | Tile[I]:
    """Sum of two integers of one type, raising OverflowError when it leaves the type. This is the explicit form: the
    plain `+` wraps modulo 2**bits and never raises on overflow. Elementwise on tiles.
    """
    intercepted_by_capture("math.checked_add")
