from ._base import Binary, _libm, fp, intercepted_by_capture, operation


@Binary
@_libm
@operation
def fmod[F: fp](x: F, y: F) -> F:
    """Remainder of x divided by y, with the sign of x, as C's fmod gives it; a zero y or an infinite x gives NaN, and a
    NaN argument gives NaN."""
    intercepted_by_capture("math.fmod")
