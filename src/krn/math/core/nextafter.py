from ._base import Binary, _libm, fp, intercepted_by_capture, operation


@Binary
@_libm
@operation
def nextafter[F: fp](x: F, y: F) -> F:
    """The next representable float after x toward y, and y when x equals y; a NaN argument gives NaN, and an infinite x
    steps inward to the largest finite value.

    Accuracy, vendor figures: Apple 0 ulp (Metal Shading Language, table 8.1); NVIDIA: see the CUDA math API, which
    states no ulp figure. Measured: no sampled ULP bound yet.

    """
    intercepted_by_capture("math.nextafter")
