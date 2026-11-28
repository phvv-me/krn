from ..._internals.forms import Analytic
from ..._internals.operation import add_row
from ...compiler.dtypes import F32, F64
from ._base import CPU, NV, _libm, fp, intercepted_by_capture, operation
from .cospi import cospi
from .sinpi import sinpi


@Analytic
@_libm
@operation
def tanpi[F: fp](x: F) -> F:
    """Tangent of pi * x, with x in units of pi; an infinite argument and a NaN argument give NaN. At a half integer,
    where the tangent has a pole, the value is the device's own and is not measured."""
    intercepted_by_capture("math.tanpi")


@add_row(tanpi, NV, CPU, operands=frozenset({F32, F64}))
def _tanpi_nv[F: fp](x: F) -> F:
    return sinpi(x) / cospi(x)
