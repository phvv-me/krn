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
    """Round toward negative infinity, returning the float type, never an int or an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (floor needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.floor")
