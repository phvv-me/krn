from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._row import _row


@operation
def _lame_value[F: fp](s: F, h2: F, k2: F, nu: F, e1: F, e2: F, qq: F, m: F, a: F, sign: F, m_sign: F) -> F:
    """The Lamé function at s for the eigenvalue a: the backward sweep from e_m = 1 down to e_0, the coefficients
    accumulated by Horner in w = h2 - s^2, then the class prefactor psi, the sign and (-1)^m for the monic form."""
    w = h2 - s * s
    e_hi = s * 0.0
    e_lo = s * 0.0
    acc = s * 0.0
    for j in range(9):
        kf = s * 0.0 + (8 - j)
        e_lo = math.where(kf == m, s * 0.0 + 1.0, e_lo)
        acc = acc * w + e_lo
        a_below, _, _ = _row(kf - 1.0, h2, k2, nu, e1, e2, qq)
        _, b_k, _ = _row(kf, h2, k2, nu, e1, e2, qq)
        _, _, c_above = _row(kf + 1.0, h2, k2, nu, e1, e2, qq)
        active = (kf > 0.5) and (kf < m + 0.5)
        divisor = math.where(active, a_below, s * 0.0 + 1.0)
        numerator = -((b_k + a) * e_lo + c_above * e_hi)
        e_new = math.where(active, numerator / divisor, s * 0.0)
        e_hi = e_lo
        e_lo = e_new
    s_power = math.where(nu > 0.25, s, s * 0.0 + 1.0)
    root_h = math.where(e1 > 0.25, math.sqrt(math.abs(s * s - h2)), s * 0.0 + 1.0)
    root_k = math.where(e2 > 0.25, math.sqrt(math.abs(s * s - k2)), s * 0.0 + 1.0)
    return sign * s_power * root_h * root_k * m_sign * acc
