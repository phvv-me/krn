from ..._internals.forms import RoundedQuotient
from ..._internals.operation import FLOAT32_64, Services, compose, operation
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Expr, Op
from ...errors import Span
from ...facts.targets import NV, Apple
from ...types.numbers.floating import fp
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
    """IEEE division x / y, correctly rounded; a zero divisor returns infinity or NaN, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (div needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return x / y
