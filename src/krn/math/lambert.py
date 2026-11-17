"""The real branches of the Lambert W function and the Wright omega function of scipy.special, as plain krn code. The
Lambert W function solves w exp(w) = x: its principal branch (scipy's k = 0) is real for x >= -1/e, and its branch
k = -1 is real for -1/e <= x <= 0. Each root is found by Halley's iteration from a closed-form start, eight fixed
steps. The Wright omega function solves w + log(w) = x for every real x by Newton's iteration. The complex branches of
lambertw are outside krn's real surface and are not offered."""

from krn import math
from krn._internals.operation import operation
from krn.types.numbers.floating import fp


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
def lambertw[F: fp](x: F) -> F:
    """The principal real branch of the Lambert W function, scipy.special.lambertw(x, 0) for real x >= -1/e; any x below
    -1/e gives NaN, where scipy returns the real part of the complex value. Halley's iteration from a branch-point
    series near -1/e, a logarithmic start elsewhere; eight steps. Measured against scipy on the test grid: relative
    1.3e-6 in float32 on apple_m4 and neon, and 6.8e-16 relative (4.4e-16 absolute) in float64 on neon; the test bound
    for float64 is 1e-14, fifteen times the measured error."""
    branch_point = -0.36787944117144233
    return math.where(x < branch_point, x * 0.0 + math.nan, _lambertw_principal(x))


@operation
def lambertw_minus_one[F: fp](x: F) -> F:
    """The branch k = -1 of the real Lambert W function, scipy.special.lambertw(x, -1) for -1/e <= x < 0; zero gives
    minus infinity, and any other x gives NaN, since the branch is real only there. Eight Halley steps from the same
    starts as the principal branch. Measured on the test grid: relative 1.4e-6 in float32 on apple_m4 and neon."""
    branch_point = -0.36787944117144233
    inside = (x >= branch_point) and (x <= 0.0)
    return math.where(inside, _lambertw_minus_one(x), x * 0.0 + math.nan)


@operation
def wrightomega[F: fp](x: F) -> F:
    """The Wright omega function, the real w > 0 with w + log(w) = x, as scipy.special.wrightomega for real x: zero at
    minus infinity, infinite at plus infinity, and omega(0) is the omega constant 0.5671432904097838. Newton's iteration
    from x - log(x) above 1.5 and exp(x) below, eight fixed steps. Measured against scipy: relative 1.3e-6 in float32 on
    apple_m4 (5.4e-7 on neon) over [-30, 30], and 1.6e-15 in float64 on neon."""
    w = math.where(x > 1.5, x - math.log(x), math.exp(x))
    for _ in range(8):
        w = w - w * (w + math.log(w) - x) / (w + 1.0)
    return math.where(x == math.inf, x, math.where(x == -math.inf, x * 0.0, w))
