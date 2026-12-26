from ..._internals.forms import RealVersioned
from ._base import AMD, CPU, NV, Apple, f32, fp, operation
from .exp import exp
from .recip import recip


@RealVersioned
@operation
def sigmoid[F: fp](x: F) -> F:
    """1 / (1 + e^-x)."""
    return 1.0 / (1.0 + exp(-x))


sigmoid.within(f32, approx={NV: 64, Apple: 64}, precise={NV: 3.5, Apple: 4, CPU: 2.5})


@sigmoid.on(NV | Apple | AMD, method="approx")
def _(x: f32):
    """The approximate sigmoid on a GPU: the approximate exponential and reciprocal."""
    return recip(1.0 + exp(-x))
