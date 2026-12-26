from ..._internals.forms import RealVersioned
from ._base import CPU, F32, NV, Apple, f32, fp, math, native, operation
from .functions import _erf_step, _erfc_step, _giles


@RealVersioned
@native(NV, nvvm={F32: "libm.erfinv"})
@operation
def erfinv[F: fp](y: F) -> F:
    """The inverse error function: the x with erf(x) = y, for y in [-1, 1]."""
    magnitude = math.abs(y)
    central = _giles(-math.log((1.0 - y) * (1.0 + y)), y)
    outer = math.abs(central)
    for _ in range(4):
        central = _erf_step(central, y)
        outer = _erfc_step(outer, 1.0 - magnitude)
    value = central if magnitude <= 0.5 else -outer if y < 0.0 else outer
    return value if magnitude < 1.0 else math.where(magnitude == 1.0, y * math.inf, math.nan)


erfinv.within(f32, approx={Apple: 3.76}, precise={NV: 2.55, Apple: 2.26, CPU: 1.86})


@erfinv.on(Apple, method="approx")
def _(y: f32):
    """The approximate erfinv of an f32 on Apple: Giles's estimate alone, with no Newton step."""
    estimate = _giles(-math.log((1.0 - y) * (1.0 + y)), y)
    edge = y * math.inf
    return edge if math.abs(y) == 1.0 else estimate
