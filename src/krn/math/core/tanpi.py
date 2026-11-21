from ..._internals.forms import Analytic
from ..._internals.operation import operation, specialize
from ...compiler.dtypes import F32, F64
from ...facts.targets import CPU, NV
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import fp
from .cospi import cospi
from .sinpi import sinpi


@Analytic
@_libm
@operation
def tanpi[F: fp](x: F) -> F:
    """Tangent of pi * x, with x in units of pi; an infinite argument and a NaN argument give NaN. At a half integer,
    where the tangent has a pole, the value is the device's own and is not measured.

    Accuracy, vendor figures: Apple 6 ulp (Metal Shading Language, table 8.1); NVIDIA: the composite
    sinpi(x) / cospi(x), since libdevice has no tanpi, so no vendor figure. Measured: no sampled ULP bound yet.
    Related: tan, which takes its argument in radians.

    """
    intercepted_by_capture("math.tanpi")


@specialize(tanpi, NV, CPU, operands=frozenset({F32, F64}))
def _tanpi_nv[F: fp](x: F) -> F:
    return sinpi(x) / cospi(x)
