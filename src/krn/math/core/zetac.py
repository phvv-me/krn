from ._base import Unary, fp, math, operation
from ._zeta_shifted import _zeta_shifted


@operation
def _zetac_upper[F: fp](s: F) -> F:
    """zeta(s) - 1 for s > 1 without cancellation: the terms k**-s for k from 2 to 10 are summed directly, and the
    Hurwitz tail from 11 is added, so no two nearly equal numbers are subtracted."""
    total = s * 0.0
    base = s * 0.0 + 2.0
    for _ in range(9):
        total = total + math.exp(-s * math.log(base))
        base = base + 1.0
    return total + _zeta_shifted(s, base)


@operation
def _zeta_reflected[F: fp](s: F) -> F:
    """zeta(s) for s < 0 by the functional equation zeta(s) = 2**s pi**(s - 1) sin(pi s / 2) Gamma(1 - s) zeta(1 - s).
    The sine reduces s / 2 to [-1/2, 1/2] exactly, so it is exactly zero at every even negative integer."""
    half = s * 0.5
    whole = math.rint(half)
    odd = math.floor(whole * 0.5) * 2.0 != whole
    sign = -(s * 0.0 + 1.0) if odd else s * 0.0 + 1.0
    sine = sign * math.sinpi(half - whole)
    one_minus = 1.0 - s
    log_power = s * 0.6931471805599453 + (s - 1.0) * 1.1447298858494002
    scale = (
        math.exp(log_power) * math.gamma(one_minus)
        if one_minus <= 34.0
        else math.exp(log_power + math.gammaln(one_minus))
    )
    return scale * sine * _zeta_shifted(one_minus, one_minus * 0.0 + 1.0)


@Unary
@operation
def zetac[F: fp](s: F) -> F:
    """The Riemann zeta function minus one, as scipy.special.zetac: zeta(s) - 1 for every real s except 1, where it is
    infinity; zero at +inf and NaN at -inf."""
    lower = _zeta_shifted(s, s * 0.0 + 1.0) - 1.0
    value = _zetac_upper(s) if s > 1.0 else lower if s >= 0.0 else _zeta_reflected(s) - 1.0
    value = s * 0.0 + math.inf if s == 1.0 else value
    return 1.0 / s if s == math.inf else value
