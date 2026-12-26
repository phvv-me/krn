from ..._internals.forms import RealVersioned
from ._base import AMD, CPU, NV, Apple, f32, fp, math, operation
from .abs import abs
from .exp import exp
from .log1p import log1p
from .where import where

TERMS = (
    0.9999987483024597,
    -0.4998696446418762,
    0.3310944736003876,
    -0.23503850400447845,
    0.1492236852645874,
    -0.0664016455411911,
    0.01414097286760807,
)


@RealVersioned
@operation
def softplus[F: fp](x: F) -> F:
    """Log(1 + e^x), computed as max(x, 0) + log1p(e^-|x|), so the exponential never overflows."""
    return where(x > 0.0, x, 0.0) + log1p(exp(-abs(x)))


softplus.within(f32, approx={NV: 58, Apple: 56}, precise={NV: 2.7, Apple: 3.2, CPU: 1.56})


@softplus.on(NV | Apple | AMD, method="approx")
def _(x: f32):
    """The approximate log(1 + e^x) on a GPU: a polynomial in e^-|x| takes the place of the logarithm."""
    small = exp(-abs(x))
    return math.fmax(x, 0.0) + small * math.poly(small, TERMS)
