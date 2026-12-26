from ..._internals.forms import VersionedQuotient
from ..._internals.operation import FLOAT32_64
from ...compiler.ir import Binary as BinaryNode
from ._base import AMD, CPU, NV, Apple, Expr, Op, Services, Span, compose, f32, fp, operation
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise
from .recip import recip


def _div(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    x, y = operands
    return BinaryNode(_lanes(x.dtype, shape), Op.DIV, x, y, span=span)


@VersionedQuotient
@_elementwise
@compose(_div, NV, Apple, operands=FLOAT32_64)
@operation
def div[F: fp](x: F, y: F | float) -> F:
    """IEEE division x / y, correctly rounded; a zero divisor returns infinity or NaN, never an exception."""
    return x / y


div.within(f32, precise={NV: 0.5, Apple: 0.5, CPU: 0.5})


@div.on(NV | Apple | AMD, method="approx")
def _(x: f32, y: f32):
    """The approximate quotient on a GPU: x times the approximate reciprocal of y, which is 0 past a size of 2**126."""
    return x * recip(y)
