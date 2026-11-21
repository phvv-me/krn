from ..._internals.forms import Binary
from ..._internals.operation import native, operation
from ...compiler.dtypes import F16
from ...facts.targets import Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import fp


@Binary
@_libm
@native(Apple, air={(F16, F16): "libm.copysign"})
@operation
def copysign[F: fp](x: F, y: F) -> F:
    """Magnitude of x with the sign of y, including signed zero; a NaN operand passes through.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (copysign needs matching f32 or f64 scalars, got bf16 and bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.copysign")
