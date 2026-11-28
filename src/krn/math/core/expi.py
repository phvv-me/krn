from ._base import Unary, fp, kernel, math, operation
from ._ei_tail_sum import _ei_tail_sum
from .exp1 import exp1


@kernel
def _ei_series[F: fp](x: F) -> F:
    """Ei(x) = gamma + log(x) + sum of x**k / (k * k!) over k, for 0 < x at most 40: every term is positive, so the sum
    is accurate, and 110 terms reach far below float32 precision at 40."""
    power = x * 0.0 + 1.0
    total = x * 0.0
    for k in range(1, 111):
        power = power * x / k
        total = total + power / k
    return 0.5772156649015329 + math.log(x) + total


@kernel
def _ei_asymptotic[F: fp](x: F) -> F:
    """e**x / x times the tail sum, for x above 40; beyond 88 the exponential is taken in two factors, so the result
    overflows only where it does."""
    return (
        math.exp(x - 88.0) * (1.6516362549940e38 * _ei_tail_sum(x) / x)
        if x > 88.0
        else math.exp(x) * _ei_tail_sum(x) / x
    )


@Unary
@operation
def expi[F: fp](x: F) -> F:
    """The exponential integral Ei, the principal value of the integral of e**t / t; -E1(-x) below zero, -infinity at
    zero, and the sign of zero kept as scipy keeps it (scipy expi)."""
    return (
        -exp1(-x)
        if x < 0.0
        else math.where(
            x == 0.0,
            -math.inf,
            math.where(x == math.inf, math.inf, _ei_series(x) if x <= 40.0 else _ei_asymptotic(x)),
        )
    )
