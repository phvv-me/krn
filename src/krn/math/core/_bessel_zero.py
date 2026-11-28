from ._airy_zero import _airy_zero
from ._base import fp, math, operation
from ._bessel_value import _bessel_value


@operation
def _olver_start[F: fp](k: F, order: F, family: F) -> F:
    """Olver's start for the k-th zero of the family (DLMF 10.21.25, 10.21.32 and 10.21.33): with alpha = 2^(-1/3) (-a),
    where a is the k-th Airy zero (Ai for J, Ai' for J', Bi for Y, Bi' for Y'), it is order + alpha order^(1/3) + c
    alpha^2 order^(-1/3), with c = 3/10 for the zeros (DLMF alpha_2 = 3/10 alpha^2) and c = 7/80 for the derivatives."""
    nu = order * 0.0 + 1.0 if order < 0.5 else order
    derivative = (family > 0.5) and (family < 2.5)
    odd = family - math.floor(family * 0.5) * 2.0
    kind = (k * 0.0 + 1.0 if derivative else k * 0.0) + (k * 0.0 if odd > 0.5 else k * 0.0 + 2.0)
    alpha = -0.7937005259840998 * _airy_zero(k, kind)
    c = k * 0.0 + 0.0875 if derivative else k * 0.0 + 0.3
    cube = math.exp(math.log(nu) / 3.0)
    return nu + alpha * cube + c * alpha * alpha / cube


@operation
def _bessel_guess[F: fp](k: F, order: F, family: F) -> F:
    """The start for the k-th positive zero of the family: Y_order (0), J_order' (1), Y_order' (2) or J_order (3)."""
    mu = 4.0 * order * order
    phase = k * 0.0 + 0.75 if family < 1.5 else k * 0.0 + 0.25
    beta = (k + 0.5 * order - phase) * 3.141592653589793
    eighth = 8.0 * beta
    derivative = (family > 0.5) and (family < 2.5)
    first = mu + 3.0 if derivative else mu - 1.0
    second = 4.0 * (7.0 * mu * mu + 82.0 * mu - 9.0) / 3.0 if derivative else 4.0 * (mu - 1.0) * (7.0 * mu - 31.0) / 3.0
    mcmahon = beta - first / eighth - second / (eighth * eighth * eighth)
    ratio = k * 0.0 + 0.1 if derivative else k * 0.0 + 0.25
    olver = (order > 0.5) and (k < ratio * order)
    return _olver_start(k, order, family) if olver else mcmahon


@operation
def _bessel_zero[F: fp](k: F, order: F, family: F, tol: F) -> F:
    """The k-th positive zero of the family, by forty secant steps on _bessel_value from the start."""
    previous = _bessel_guess(k, order, family)
    current = previous * 1.0001
    value_previous = _bessel_value(previous, order, family)
    value = _bessel_value(current, order, family)
    for _ in range(40):
        step = value * 0.0 if value == value_previous else value * (current - previous) / (value - value_previous)
        step = value * 0.0 + 1.0 if step > 1.0 else value * 0.0 - 1.0 if step < -1.0 else step
        settled = (current - previous) * (current - previous) <= tol * tol * current * current
        step = value * 0.0 if settled else step
        following = current - step
        previous = current
        value_previous = value
        current = following
        value = _bessel_value(current, order, family)
    return current
