from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _lambertw_principal[F: fp](x: F) -> F:
    """W0(x) for x >= -1/e: a branch-point series near -1/e, log1p up to 3, and log x - log log x above, then Halley."""
    root = math.sqrt(2.0 * (2.718281828459045 * x + 1.0))
    near = -1.0 + root - root * root / 3.0
    far = math.log1p(x)
    large = math.log(x) - math.log(math.log(x))
    w = math.where(x < -0.3, near, math.where(x < 3.0, far, large))
    for _ in range(8):
        e = math.exp(w)
        f = w * e - x
        w = w - math.where(f == 0.0, x * 0.0, f / (e * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0)))
    return math.where(x == math.inf, x, w)


@operation
def lambertw[F: fp](x: F) -> F:
    """The principal real branch of the Lambert W function, scipy.special.lambertw(x, 0) for real x >= -1/e; any x below
    -1/e gives NaN, where scipy returns the real part of the complex value. Halley's iteration from a branch-point
    series near -1/e, a logarithmic start elsewhere; eight steps. Measured against scipy on the test grid: relative
    1.3e-6 in float32 on apple_m4 and neon, and 6.8e-16 relative (4.4e-16 absolute) in float64 on neon; the test bound
    for float64 is 1e-14, fifteen times the measured error."""
    branch_point = -0.36787944117144233
    return math.where(x < branch_point, x * 0.0 + math.nan, _lambertw_principal(x))
