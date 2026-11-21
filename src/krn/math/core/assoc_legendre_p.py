from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._assoc_legendre_nonnegative import _assoc_legendre_nonnegative


@operation
def assoc_legendre_p[F: fp](n: i32 | int, m: i32 | int, x: F) -> F:
    """The associated Legendre function P_n^m(x) with the Condon-Shortley phase, as scipy.special.assoc_legendre_p: zero
    for |m| > n; a negative order gives (-1)**|m| (n - |m|)! / (n + |m|)! times P_n^|m|, scipy's convention; NaN outside
    [-1, 1]. Measured against scipy on n <= 8 and -4 <= m <= 8: relative 5e-6 in float32 on apple_m4 and neon."""
    count = x * 0.0
    for _ in range(n):
        count = count + 1.0
    order = x * 0.0
    for _ in range(m):
        order = order + 1.0
    for _ in range(-m):
        order = order + 1.0
    odd = math.floor(order * 0.5) * 2.0 != order
    sign = math.where(odd, x * 0.0 - 1.0, x * 0.0 + 1.0)
    # (n + |m|)! / (n - |m|)! as the product of the whole numbers between, one rounding per factor
    product = x * 0.0 + 1.0
    factor = count - order + 1.0
    for _ in range(-2 * m):
        product = product * factor
        factor = factor + 1.0
    ratio = 1.0 / product
    root = math.sqrt(1.0 - x * x)
    mirrored = sign * ratio * _assoc_legendre_nonnegative(n, -m, x, root)
    value = math.where(m < 0, mirrored, _assoc_legendre_nonnegative(n, m, x, root))
    return math.where(order > count, x * 0.0, value)
