from ..._internals.forms import RoundedQuotient
from ..._internals.operation import FLOAT32_64
from ...compiler.ir import Binary as BinaryNode
from ._base import NV, Apple, Expr, Op, Services, Span, compose, fp, operation
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise


def _div(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    x, y = operands
    return BinaryNode(_lanes(x.dtype, shape), Op.DIV, x, y, span=span)


@RoundedQuotient
@_elementwise
@compose(_div, NV, Apple, operands=FLOAT32_64)
@operation
def div[F: fp](x: F, y: F | float) -> F:
    """IEEE division x / y, correctly rounded; a zero divisor returns infinity or NaN, never an exception."""
    return x / y
