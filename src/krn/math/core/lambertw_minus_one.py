from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _lambertw_minus_one[F: fp](x: F) -> F:
    """W_-1(x) for -1/e <= x < 0: the branch-point series with the minus root near -1/e, and log(-x) - log(-log(-x))
    above -0.3, then Halley. Zero gives minus infinity."""
    root = math.sqrt(2.0 * (2.718281828459045 * x + 1.0))
    near = -1.0 - root - root * root / 3.0
    far = math.log(-x) - math.log(-math.log(-x))
    w = math.where(x < -0.3, near, far)
    for _ in range(8):
        e = math.exp(w)
        f = w * e - x
        w = w - math.where(f == 0.0, x * 0.0, f / (e * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0)))
    return math.where(x == 0.0, x * 0.0 - math.inf, w)


@operation
def lambertw_minus_one[F: fp](x: F) -> F:
    """The branch k = -1 of the real Lambert W function, scipy.special.lambertw(x, -1) for -1/e <= x < 0; zero gives
    minus infinity, and any other x gives NaN, since the branch is real only there. Eight Halley steps from the same
    starts as the principal branch. Measured on the test grid: relative 1.4e-6 in float32 on apple_m4 and neon."""
    branch_point = -0.36787944117144233
    inside = (x >= branch_point) and (x <= 0.0)
    return math.where(inside, _lambertw_minus_one(x), x * 0.0 + math.nan)
