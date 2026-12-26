from ..._internals.forms import RealVersioned
from ._base import AMD, CPU, NV, Apple, f32, fp, math, operation
from .abs import abs
from .exp import exp
from .functions import _erfc_corrected
from .recip import recip

TAIL = (
    0.08035020530223846,
    0.07109197229146957,
    0.1325378119945526,
    -0.12318798154592514,
    0.44694140553474426,
    -0.3868273198604584,
    0.27909454703330994,
)


@RealVersioned
@operation
def ndtr[F: fp](x: F) -> F:
    """The standard normal cumulative distribution function Phi(x) = erfc(-x / sqrt 2) / 2; NaN gives NaN."""
    return 0.5 * _erfc_corrected(-x, 4097.0, 1.2101617104478969e-08)


ndtr.within(f32, approx={NV: 116, Apple: 115}, precise={NV: 5.2, Apple: 3.9, CPU: 3.75})


@ndtr.on(NV | Apple | AMD, method="approx")
def _(x: f32):
    """The approximate Phi on a GPU: a tail of e**(-x**2 / 2) times a polynomial in 1 / (1 + |x| / 5)."""
    near = recip(math.fma(abs(x), 0.2, 1.0))
    tail = exp(-0.5 * x * x) * near * math.poly(near, TAIL)
    return 1.0 - tail if x > 0.0 else tail
