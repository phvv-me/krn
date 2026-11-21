from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import fp


@Binary
@_libm
@operation
def fmod[F: fp](x: F, y: F) -> F:
    """Remainder of x divided by y, with the sign of x, as C's fmod gives it; a zero y or an infinite x gives NaN, and a
    NaN argument gives NaN.

    Accuracy, vendor figures: Apple 0 ulp (Metal Shading Language, table 8.1); NVIDIA: see the CUDA math API, which
    states no ulp figure. Measured: no sampled ULP bound yet.
    Related: `%`, which floors the quotient, so the two differ in sign when x is negative.

    """
    intercepted_by_capture("math.fmod")
