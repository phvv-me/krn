from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ._hankel_pq import _hankel_pq
from ._miller_j01 import _miller_j01


@kernel
def _j0_series[F: fp](x: F) -> F:
    """J0(x) by its power series, for 0 at most x at most 2, where the alternating terms cost about one digit: the term
    ratio is -(x**2/4) over k**2. Below 2 it is closer to the last digit than the zero factored form, which matters
    for y0, whose zero at 0.89 magnifies the error of J0 there."""
    quarter = x * x * 0.25
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 25):
        term = term * (-quarter / (k * k))
        total = total + term
    return total


@kernel
def _j0_zeros[F: fp](x: F) -> F:
    """J0(x) for 0 at most x at most 8, with its zeros at 2.4048 and 5.5201 factored out exactly: J0 = (z - Z1)(z - Z2)
    R(z) with z = x**2, and R(z) = G(z) / (z + 4) for a Chebyshev series G of degree 14 on [0, 64], which is accurate to
    about 1e-15. The rounding of x * x is carried as zerr, and each zero is split into a head with 24 bits, whose
    difference from z is exact, and a tail, so the factors stay exact next to the zeros."""
    z = x * x
    zerr = math.fma(x, x, -z)
    near = ((z - 5.783185958862305) - 4.084479833675995e-09 + zerr) * (
        (z - 30.471261978149414) - 3.655126723365782e-07 + zerr
    )
    g = math.chebval(
        (z - 32.0) / 32.0,
        (
            0.029717771789812945,
            -0.016762078625468028,
            -0.013385722508776303,
            0.008118529155052245,
            -0.0019651247140134638,
            0.0002821130444124731,
            -2.7513450125655637e-05,
            1.9620923710056126e-06,
            -1.0732170791265363e-07,
            4.658567700847222e-09,
            -1.6467165003782645e-10,
            4.837437004150261e-12,
            -1.2006168997988113e-13,
            2.5522831015505834e-15,
            -4.7011841798928294e-17,
        ),
    )
    return near * g / (z + 4.0)


@Unary
@operation
def j0[F: fp](x: F) -> F:
    """The Bessel function of the first kind of order 0, even and one at zero; NaN at infinity, as scipy gives, and
    accurate at large whole x, where the phase x - pi/4 is never rounded.

    Approximate, measured on apple_m4 over uniform float32 operands: absolute error 1.2e-7 on [0, 2], 9e-8 on (2, 8],
    1.6e-7 on (8, 30], 3.6e-8 on (30, 300], and 1.3e-9 to 1e-8 beyond 300 (the test bounds are 1e-6, 5e-6 and 5e-5
    there). Its zeros at 2.4048 and 5.5201 are factored out; the zero at 8.6537 is left to the recurrence.
    """
    ax = math.abs(x)
    series = _j0_series(math.where(ax <= 2.0, ax, 2.0))
    near = _j0_zeros(math.where(ax <= 8.0, ax, 8.0))
    miller, _ = _miller_j01(ax)
    p, q = _hankel_pq(ax, ax * 0.0)
    hankel = 0.5641895835477563 / math.sqrt(ax) * ((p + q) * math.cos(ax) + (p - q) * math.sin(ax))
    return math.where(
        ax == math.inf,
        math.nan,
        math.where(ax <= 2.0, series, math.where(ax <= 8.0, near, math.where(ax <= 30.0, miller, hankel))),
    )
