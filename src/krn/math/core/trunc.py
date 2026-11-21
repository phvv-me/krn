from ..._internals.forms import Unary
from ..._internals.operation import FLOAT32_64, Services, compose, native, operation
from ...compiler.dtypes import F16
from ...compiler.ir import Expr, Fn, Math
from ...errors import Span
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...types.numbers.floating import fp
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise


def _trunc(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.TRUNC, operands, span=span)


@Unary
@_elementwise
@native(Apple, air={F16: "libm.trunc"})
@compose(_trunc, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def trunc[F: fp](x: F) -> F:
    """Round toward zero."""
    intercepted_by_capture("math.trunc")
