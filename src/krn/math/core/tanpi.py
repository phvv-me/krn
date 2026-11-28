from ..._internals.forms import Analytic
from ._base import CPU, NV, _libm, f32, f64, fp, intercepted_by_capture, operation
from .cospi import cospi
from .sinpi import sinpi


@Analytic
@_libm
@operation
def tanpi[F: fp](x: F) -> F:
    """Tangent of pi * x, with x in units of pi; an infinite argument and a NaN argument give NaN. At a half integer,
    where the tangent has a pole, the value is the device's own and is not measured."""
    intercepted_by_capture("math.tanpi")


@tanpi.on(NV | CPU)
def _tanpi_nv[F: (f32, f64)](x: F) -> F:
    return sinpi(x) / cospi(x)
