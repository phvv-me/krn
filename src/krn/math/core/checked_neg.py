from typing import overload

from ..._internals.operation import Services, compose, operation
from ...compiler.dtypes import INTEGERS
from ...compiler.ir import Expr, Op
from ...compiler.ir import Unary as UnaryNode
from ...errors import Span
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tile import Rank, Tile
from ...types.numbers.integer import Integer
from ._lanes import _lanes
from ._operand_sets import Shape


def _exact_negation(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`-a` with the overflow check of `checked_neg`: a signed minimum has no negation in its type."""
    (a,) = operands
    return lower.checked(UnaryNode(_lanes(a.dtype, shape), Op.NEG, a, span=span), explicit=True)


@overload
def checked_neg[I: Integer](a: I) -> I: ...


@overload
def checked_neg[I: Integer, D: Rank](a: Tile[I, D]) -> Tile[I, D]: ...


@compose(_exact_negation, Target, operands=INTEGERS)
@operation
def checked_neg[I: Integer](a: I | Tile[I]) -> I | Tile[I]:
    """Negation of an integer, raising OverflowError for the minimum of a signed type, which has no negation in its
    type. The explicit form of unary `-`, which wraps modulo 2**bits. Elementwise on tiles."""
    intercepted_by_capture("math.checked_neg")
