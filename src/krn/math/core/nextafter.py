from ._base import Binary, _libm, fp, intercepted_by_capture, operation


@Binary
@_libm
@operation
def nextafter[F: fp](x: F, y: F) -> F:
    """The next representable float after x toward y, and y when x equals y; a NaN argument gives NaN, and an infinite x
    steps inward to the largest finite value."""
    intercepted_by_capture("math.nextafter")
