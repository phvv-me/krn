from typing import overload

from ._base import INTEGERS, Integer, Op, Rank, Target, Tile, compose, intercepted_by_capture, operation
from ._exact import _exact


@overload
def checked_sub[I: Integer](a: I, b: I | int) -> I: ...


@overload
def checked_sub[I: Integer, D: Rank](a: Tile[I, D], b: Tile[I, D]) -> Tile[I, D]: ...


@overload
def checked_sub[I: Integer, D: Rank](a: Tile[I, D], b: I | int) -> Tile[I, D]: ...


@compose(_exact("checked_sub", Op.SUB), Target, operands=INTEGERS)
@operation
def checked_sub[I: Integer](a: I | Tile[I], b: I | int | Tile[I]) -> I | Tile[I]:
    """Difference of two integers of one type, raising OverflowError when it leaves the type. The explicit form of `-`,
    which wraps modulo 2**bits. Elementwise on tiles."""
    intercepted_by_capture("math.checked_sub")
