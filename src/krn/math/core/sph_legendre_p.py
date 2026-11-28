from ._assoc_legendre_nonnegative import _assoc_legendre_nonnegative
from ._base import fp, i32, math, operation


@operation
def sph_legendre_p[F: fp](n: i32 | int, m: i32 | int, theta: F) -> F:
    """The normalized associated Legendre function of scipy.special.sph_legendre_p: sqrt((2n + 1) / (4 pi) (n - |m|)! /
    (n + |m|)!) P_n^m(cos theta), zero for |m| > n."""
    count = theta * 0.0
    for _ in range(n):
        count = count + 1.0
    order = theta * 0.0
    for _ in range(m):
        order = order + 1.0
    for _ in range(-m):
        order = order + 1.0
    odd = math.floor(order * 0.5) * 2.0 != order
    sign = theta * 0.0 - 1.0 if odd else theta * 0.0 + 1.0
    ratio = math.exp(0.5 * (math.gammaln(count - order + 1.0) - math.gammaln(count + order + 1.0)))
    norm = math.sqrt((2.0 * count + 1.0) / 12.566370614359172) * ratio
    x = math.cos(theta)
    root = math.abs(math.sin(theta))
    mirrored = sign * _assoc_legendre_nonnegative(n, -m, x, root)
    value = norm * (mirrored if m < 0 else _assoc_legendre_nonnegative(n, m, x, root))
    return theta * 0.0 if order > count else value
