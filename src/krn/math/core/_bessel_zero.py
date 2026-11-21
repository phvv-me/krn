from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._airy_zero import _airy_zero
from ._bessel_value import _bessel_value


@operation
def _olver_start[F: fp](k: F, order: F, family: F) -> F:
    """Olver's start for the k-th zero of the family (DLMF 10.21.25, 10.21.32 and 10.21.33): with alpha = 2^(-1/3) (-a),
    where a is the k-th Airy zero (Ai for J, Ai' for J', Bi for Y, Bi' for Y'), it is order + alpha order^(1/3) +
    c alpha^2 order^(-1/3), with c = 3/10 for the zeros (DLMF alpha_2 = 3/10 alpha^2) and c = 7/80 for the
    derivatives. The derivative constant is empirical: checked against scipy over orders 0 to 60 and k 1 to 40, not
    taken from DLMF."""
    nu = math.where(order < 0.5, order * 0.0 + 1.0, order)
    derivative = (family > 0.5) and (family < 2.5)
    odd = family - math.floor(family * 0.5) * 2.0
    kind = math.where(derivative, k * 0.0 + 1.0, k * 0.0) + math.where(odd > 0.5, k * 0.0, k * 0.0 + 2.0)
    alpha = -0.7937005259840998 * _airy_zero(k, kind)
    c = math.where(derivative, k * 0.0 + 0.0875, k * 0.0 + 0.3)
    cube = math.exp(math.log(nu) / 3.0)
    return nu + alpha * cube + c * alpha * alpha / cube


@operation
def _bessel_guess[F: fp](k: F, order: F, family: F) -> F:
    """The start for the k-th positive zero of the family: Y_order (0), J_order' (1), Y_order' (2) or J_order (3).
    McMahon's (DLMF 10.21.19 and 10.21.20): with mu = 4 order**2 and beta = (k + order / 2 - phase) pi, the zero is
    beta - c1 / (8 beta) - c2 / (8 beta)**3, with phase 3/4 for Y_order and J_order' and 1/4 for Y_order' and J_order,
    (c1, c2) = (mu - 1, 4 (mu - 1) (7 mu - 31) / 3) for the zeros of J and Y, and (mu + 3, 4 (7 mu**2 + 82 mu - 9) / 3)
    for the zeros of J' and Y'. Olver's (_olver_start) replaces it where k < order / 4 (zeros) or k < order / 10
    (derivatives), where McMahon's start is a unit or more off."""
    mu = 4.0 * order * order
    phase = math.where(family < 1.5, k * 0.0 + 0.75, k * 0.0 + 0.25)
    beta = (k + 0.5 * order - phase) * 3.141592653589793
    eighth = 8.0 * beta
    derivative = (family > 0.5) and (family < 2.5)
    first = math.where(derivative, mu + 3.0, mu - 1.0)
    second = math.where(
        derivative,
        4.0 * (7.0 * mu * mu + 82.0 * mu - 9.0) / 3.0,
        4.0 * (mu - 1.0) * (7.0 * mu - 31.0) / 3.0,
    )
    mcmahon = beta - first / eighth - second / (eighth * eighth * eighth)
    ratio = math.where(derivative, k * 0.0 + 0.1, k * 0.0 + 0.25)
    olver = (order > 0.5) and (k < ratio * order)
    return math.where(olver, _olver_start(k, order, family), mcmahon)


@operation
def _bessel_zero[F: fp](k: F, order: F, family: F, tol: F) -> F:
    """The k-th positive zero of the family, by forty secant steps on _bessel_value from the start. The secant method
    needs no derivative, and the family J_order never selects jv(order + 1), the value that the Bessel module returns
    as NaN at the zeros of J_order (reported to math-a). A step is limited to one unit, below the spacing of about pi
    between zeros, and frozen once the iterates agree to tol relative (the square root of the machine epsilon): closer
    than that the values differ by rounding alone, and a secant step on them leaps to a neighbouring zero (measured: the
    39th zero of J_2 went to 125.86 instead of 124.86 in float64)."""
    previous = _bessel_guess(k, order, family)
    current = previous * 1.0001
    value_previous = _bessel_value(previous, order, family)
    value = _bessel_value(current, order, family)
    for _ in range(40):
        step = math.where(value == value_previous, value * 0.0, value * (current - previous) / (value - value_previous))
        step = math.where(step > 1.0, value * 0.0 + 1.0, math.where(step < -1.0, value * 0.0 - 1.0, step))
        settled = (current - previous) * (current - previous) <= tol * tol * current * current
        step = math.where(settled, value * 0.0, step)
        following = current - step
        previous = current
        value_previous = value
        current = following
        value = _bessel_value(current, order, family)
    return current
