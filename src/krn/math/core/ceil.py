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


def _ceil(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.CEIL, operands, span=span)


@Unary
@_elementwise
@native(Apple, air={F16: "libm.ceil"})
@compose(_ceil, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def ceil[F: fp](x: F) -> F:
    """Round toward positive infinity, returning the float type, never an int or an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (ceil needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.ceil")
