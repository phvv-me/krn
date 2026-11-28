from ..._internals.operation import FLOAT32_64
from ...compiler.ir import Fn, Math
from ._base import (
    CPU,
    F16,
    NV,
    Apple,
    Expr,
    Services,
    Span,
    Unary,
    compose,
    fp,
    intercepted_by_capture,
    native,
    operation,
)
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise


def _floor(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.FLOOR, operands, span=span)


@Unary
@_elementwise
@native(Apple, air={F16: "libm.floor"})
@compose(_floor, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def floor[F: fp](x: F) -> F:
    """Round toward negative infinity, returning the float type, never an int or an exception."""
    intercepted_by_capture("math.floor")
