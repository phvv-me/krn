from ..._internals.forms import RealVersioned
from ._base import AMD, CPU, NV, Apple, f32, fp, operation
from .exp import exp
from .recip import recip


@RealVersioned
@operation
def silu[F: fp](x: F) -> F:
    """X * sigmoid(x)."""
    return x / (1.0 + exp(-x))


silu.within(f32, approx={NV: 65, Apple: 65}, precise={NV: 3.2, Apple: 4, CPU: 2.5})


@silu.on(NV | Apple | AMD, method="approx")
def _(x: f32):
    """The approximate x * sigmoid(x) on a GPU: the approximate exponential and reciprocal."""
    return x * recip(1.0 + exp(-x))
