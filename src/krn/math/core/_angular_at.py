from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _series_at[F: fp](x: F, c2: F, s: F, m: F, lam: F, start: F, odd: F) -> tuple[F, F]:
    """The series sum a_k x^k and its derivative sum k a_k x^(k-1) over 360 terms of one parity chain: the even chain
    (odd = 0) starts at a_0 = start, the odd chain (odd = 1) starts at a_1 = start. The chain of the other parity stays
    zero, so both chains are summed and the result is the one selected by the start."""
    x2 = x * x
    x_safe = math.where(x == 0.0, x * 0.0 + 1.0, x)
    value = x * 0.0
    slope = x * 0.0
    a_k = start
    a_km2 = x * 0.0
    a_km4 = x * 0.0
    power = x * 0.0 + (1.0 - odd) + odd * x
    for j in range(180):
        kf = 2.0 * (x * 0.0 + j) + odd
        value = value + a_k * power
        slope = slope + kf * a_k * power / x_safe
        a_next = -(
            (lam - m * m - 2.0 * kf * kf) * a_k + ((kf - 2.0) * (kf - 1.0) - lam - s * c2) * a_km2 + s * c2 * a_km4
        ) / ((kf + 2.0) * (kf + 1.0))
        a_km4 = a_km2
        a_km2 = a_k
        a_k = a_next
        power = power * x2
    slope = math.where(x == 0.0, odd * start, slope)
    return value, slope


@operation
def _angular_at[F: fp](x: F, c2: F, s: F, m: F, lam: F, a_even: F, a_odd: F) -> tuple[F, F]:
    """The angular function and its derivative at x for the characteristic value lam: the even chain from a_even and
    the odd chain from a_odd (one of them is zero, from the parity of n - m)."""
    even_value, even_slope = _series_at(x, c2, s, m, lam, a_even, x * 0.0)
    odd_value, odd_slope = _series_at(x, c2, s, m, lam, a_odd, x * 0.0 + 1.0)
    return even_value + odd_value, even_slope + odd_slope
