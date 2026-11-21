from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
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
    return 0.5772156649015329 + math.log(x) + total  # gamma, Euler's constant


@kernel
def _ei_asymptotic[F: fp](x: F) -> F:
    """e**x / x times the tail sum, for x above 40; beyond 88 the exponential is taken in two factors, so the result
    overflows only where it does."""
    return math.where(
        x > 88.0,
        math.exp(x - 88.0) * (1.6516362549940e38 * _ei_tail_sum(x) / x),
        math.exp(x) * _ei_tail_sum(x) / x,
    )


@Unary
@operation
def expi[F: fp](x: F) -> F:
    """The exponential integral Ei, the principal value of the integral of e**t / t; -E1(-x) below zero, -infinity at
    zero, and the sign of zero kept as scipy keeps it (scipy expi).

    Approximate, measured on apple_m4 over a dense grid of float32 values: 9 ulp where the magnitude is at least 0.1,
    and an absolute error of 1e-7 below that, near its zero at x about 0.3725, where the terms of the series cancel
    (5.8e-8 measured on apple_m4, and 6.5e-8 on NVIDIA's sm_120a, whose rounding differs there).
    """
    return math.where(
        x < 0.0,
        -exp1(-x),
        math.where(
            x == 0.0,
            -math.inf,
            math.where(x == math.inf, math.inf, math.where(x <= 40.0, _ei_series(x), _ei_asymptotic(x))),
        ),
    )
