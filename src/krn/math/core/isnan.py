from ..._internals.forms import Predicate
from ..._internals.operation import FLOAT32_64
from ...compiler.dtypes import U1
from ...compiler.ir import Binary as BinaryNode
from ...types.numbers.integer import u1
from ._base import NV, Apple, Expr, Op, Services, Span, compose, fp, operation
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise


def _isnan(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    x = operands[0]
    return BinaryNode(_lanes(U1, shape), Op.NE, x, x, span=span)


@Predicate
@_elementwise
@compose(_isnan, NV, Apple, operands=FLOAT32_64)
@operation
def isnan[F: fp](x: F) -> u1:
    """Test IEEE NaN without an exception."""
    return u1(x != x)
