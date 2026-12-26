from ..._internals.forms import RealVersioned
from ._base import AMD, CPU, NV, Apple, f32, fp, operation
from .functions import _erfc_corrected
from .ndtr import ndtr


@RealVersioned
@operation
def gelu[F: fp](x: F) -> F:
    """X * Phi(x), the exact Gaussian form."""
    return 0.5 * x * _erfc_corrected(-x, 4097.0, 1.2101617104478969e-08)


gelu.within(f32, approx={NV: 115, Apple: 118}, precise={NV: 5.8, Apple: 3.7, CPU: 4.5})


@gelu.on(NV | Apple | AMD, method="approx")
def _(x: f32):
    """The approximate x * Phi(x) on a GPU, of the exact Gaussian form and not of its tanh."""
    return x * ndtr(x)
