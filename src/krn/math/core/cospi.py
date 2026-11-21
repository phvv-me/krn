from ..._internals.forms import Analytic
from ..._internals.operation import operation, specialize
from ...compiler.dtypes import F32, F64
from ...facts.targets import CPU
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import fp
from .abs import abs
from .cos import cos
from .floor import floor
from .round import round as rint
from .sin import sin
from .where import where


@Analytic
@_libm
@operation
def cospi[F: fp](x: F) -> F:
    """Cosine of pi * x, with x in units of pi; an infinite argument and a NaN argument give NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 1 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: cos, which takes its argument in radians.

    """
    intercepted_by_capture("math.cospi")


@specialize(cospi, CPU, operands=frozenset({F32, F64}))
def _cospi_cpu[F: fp](x: F) -> F:
    """cos(pi x) from x reduced by halves, as `_sinpi_cpu` reduces it: a half integer gives +0."""
    even = abs(x) >= 9007199254740992.0  # from 2**53 on every float is an even whole number, and x + x may overflow
    held = where(even, x * 0.0, x)  # zero for a finite x, a NaN for an infinite one
    n = rint(held + held)
    rest = held - n * 0.5
    q = n - 4.0 * floor(n * 0.25)
    s = sin(rest * 3.141592653589793)
    c = cos(rest * 3.141592653589793)
    value = where(q == 0.0, c, where(q == 1.0, -s, where(q == 2.0, -c, s)))
    return where(value == 0.0, 0.0, value)
