from ..._internals.forms import Predicate
from ..._internals.operation import FLOAT32_64
from ...compiler.dtypes import U1
from ...compiler.ir import Binary as BinaryNode
from ...types.numbers.integer import u1
from ._base import NV, Apple, Const, Expr, Op, Services, Span, compose, fp, operation
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise


def _isfinite(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`x - x` is zero for a finite x and NaN for an infinite or NaN one, so it is zero exactly when x is finite."""
    x = operands[0]
    difference = BinaryNode(_lanes(x.dtype, shape), Op.SUB, x, x, span=span)
    return BinaryNode(_lanes(U1, shape), Op.EQ, difference, Const(x.dtype, 0.0, span=span), span=span)


@Predicate
@_elementwise
@compose(_isfinite, NV, Apple, operands=FLOAT32_64)
@operation
def isfinite[F: fp](x: F) -> u1:
    """Test IEEE finiteness without an exception."""
    return u1((x - x) == 0)
