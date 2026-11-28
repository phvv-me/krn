from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._assoc_legendre_nonnegative import _assoc_legendre_nonnegative


@operation
def sph_legendre_p[F: fp](n: i32 | int, m: i32 | int, theta: F) -> F:
    """The normalized associated Legendre function of scipy.special.sph_legendre_p: sqrt((2n + 1) / (4 pi) (n - |m|)! /
    (n + |m|)!) P_n^m(cos theta), zero for |m| > n. For a negative order the sign (-1)**|m| applies once, and the
    normalization is that of |m|, as scipy has it. The sine is |sin theta|, so the value is even in theta as cos theta
    is. Measured with the measure tool on n <= 8, orders -9 to 8 and the wide sample of theta: largest relative error
    4.1e-6 in float32 on apple_m4 and 2.7e-6 on neon."""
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
