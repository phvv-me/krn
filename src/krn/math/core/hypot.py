from ._base import Apple, Binary, _libm, f32, fp, intercepted_by_capture, operation
from .copysign import copysign
from .fma import fma
from .isfinite import isfinite
from .sqrt import sqrt


@Binary
@_libm
@operation
def hypot[F: fp](x: F, y: F) -> F:
    """The Euclidean length sqrt(x * x + y * y), without overflow or underflow of the squares; infinity wins over
    NaN."""
    intercepted_by_capture("math.hypot")


@hypot.on(Apple)
def _hypot_apple(x: f32, y: f32):
    a = copysign(x, 1.0)
    b = copysign(y, 1.0)
    big = a if a >= b else b
    small = b if a >= b else a
    scaled = small / big if big > 0.0 else small
    magnitude = big * sqrt(fma(scaled, scaled, 1.0))
    return a if (a == a and not isfinite(a)) else b if (b == b and not isfinite(b)) else magnitude
