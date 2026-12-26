from ...facts.targets import AMD
from ._base import F16, Apple, Binary, _libm, f32, fp, intercepted_by_capture, math, native, operation, u32


@Binary
@_libm
@native(Apple, air={(F16, F16): "libm.copysign"})
@operation
def copysign[F: fp](x: F, y: F) -> F:
    """Magnitude of x with the sign of y, including signed zero; a NaN operand passes through."""
    intercepted_by_capture("math.copysign")


@copysign.on(AMD)
def _copysign_amd(x: f32, y: f32):
    """Preserve the magnitude bits and NaN payload without a device library call."""
    magnitude = math.bitcast(x, u32) & u32(0x7FFFFFFF)
    sign = math.bitcast(y, u32) & u32(0x80000000)
    return math.bitcast(magnitude | sign, f32)
