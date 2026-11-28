from ._base import F16, Apple, Binary, _libm, fp, intercepted_by_capture, native, operation


@Binary
@_libm
@native(Apple, air={(F16, F16): "libm.copysign"})
@operation
def copysign[F: fp](x: F, y: F) -> F:
    """Magnitude of x with the sign of y, including signed zero; a NaN operand passes through."""
    intercepted_by_capture("math.copysign")
