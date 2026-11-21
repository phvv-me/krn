from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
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
    The sine reduces s / 2 to [-1/2, 1/2] exactly, so it is exactly zero at every even negative integer. Past 1 - s = 34
    the factors are multiplied in logarithms, so the value is finite wherever it is (scipy gives -2.3e215 at -200.5)."""
    half = s * 0.5
    whole = math.rint(half)
    odd = math.floor(whole * 0.5) * 2.0 != whole
    sign = math.where(odd, -(s * 0.0 + 1.0), s * 0.0 + 1.0)
    sine = sign * math.sinpi(half - whole)
    one_minus = 1.0 - s
    log_power = s * 0.6931471805599453 + (s - 1.0) * 1.1447298858494002
    scale = math.where(
        one_minus <= 34.0, math.exp(log_power) * math.gamma(one_minus), math.exp(log_power + math.gammaln(one_minus))
    )
    return scale * sine * _zeta_shifted(one_minus, one_minus * 0.0 + 1.0)


@Unary
@operation
def zetac[F: fp](s: F) -> F:
    """The Riemann zeta function minus one, as scipy.special.zetac: zeta(s) - 1 for every real s except 1, where it is
    infinity; zero at +inf and NaN at -inf. Above 1 it is summed without cancellation (_zetac_upper), on [0, 1) it is
    the Euler-Maclaurin Hurwitz zeta at 1 minus one, and below zero the functional equation (_zeta_reflected). Measured
    against scipy float64 on the test grid, in float32 on apple_m4 and neon: relative 1.9e-6, the worst near s = -30.5;
    in float64 on neon: 2.2e-15 relative on that grid, and 1.5e-13 at s from -100 to -250, where the rounding of gammaln
    grows with |s|. In float32 the error grows with |s| toward the overflow, 1.4e-5 near s = -60 on apple_m4."""
    lower = _zeta_shifted(s, s * 0.0 + 1.0) - 1.0
    value = math.where(s > 1.0, _zetac_upper(s), math.where(s >= 0.0, lower, _zeta_reflected(s) - 1.0))
    value = math.where(s == 1.0, s * 0.0 + math.inf, value)
    return math.where(s == math.inf, 1.0 / s, value)
