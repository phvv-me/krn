from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import fp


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
