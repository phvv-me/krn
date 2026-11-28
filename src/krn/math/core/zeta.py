from ._base import Binary, fp, math, operation
from ._zeta_shifted import _zeta_shifted


@Binary
@operation
def zeta[F: fp](s: F, q: F) -> F:
    """The Hurwitz zeta function sum over k >= 0 of (q + k) ** -s, for s >= 1 and q >= 0. It is infinity at s = 1 and at
    q = 0 for s > 1, as scipy's; any other argument gives NaN. Euler-Maclaurin with nine terms and six Bernoulli
    corrections."""
    value = s * 0.0 + math.inf if (s == 1.0) or (q == 0.0) else _zeta_shifted(s, q)
    return math.where((s >= 1.0) and ((q >= 0.0) or ((s == 1.0) and (q != q))), value, math.nan)
