from ..._internals.forms import Analytic
from ..._internals.operation import operation, specialize
from ...compiler.dtypes import F32, F64
from ...facts.targets import CPU
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import fp
from .abs import abs
from .copysign import copysign
from .cos import cos
from .floor import floor
from .round import round as rint
from .sin import sin
from .where import where


@Analytic
@_libm
@operation
def sinpi[F: fp](x: F) -> F:
    """Sine of pi * x, with x in units of pi; an infinite argument and a NaN argument give NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 1 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: sin, which takes its argument in radians.

    """
    intercepted_by_capture("math.sinpi")


@specialize(sinpi, CPU, operands=frozenset({F32, F64}))
def _sinpi_cpu[F: fp](x: F) -> F:
    """sin(pi x) from x reduced by halves, which is exact: x = n / 2 + r with n whole and |r| at most 1/4. The rounded
    pi then multiplies r alone, so a whole x gives a zero with the sign of x, and a large x loses nothing."""
    even = abs(x) >= 9007199254740992.0  # from 2**53 on every float is an even whole number, and x + x may overflow
    held = where(even, x * 0.0, x)  # zero for a finite x, a NaN for an infinite one
    n = rint(held + held)
    rest = held - n * 0.5
    q = n - 4.0 * floor(n * 0.25)
    s = sin(rest * 3.141592653589793)
    c = cos(rest * 3.141592653589793)
    value = where(q == 0.0, s, where(q == 1.0, c, where(q == 2.0, -s, -c)))
    return where(value == 0.0, copysign(0.0, x), value)
