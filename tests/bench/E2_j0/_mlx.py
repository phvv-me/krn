"""Special function folder E2 in MLX: the Bessel function J0, which MLX lacks, by the forms of Numerical Recipes
(bessj0): a rational function of x^2 below 8, and the asymptotic form sqrt(2 / (pi x)) (P cos(x - pi / 4) - (8 / x) Q
sin(x - pi / 4)) above. Both forms together take more constants than `mx.compile` fuses into one kernel, so each is
its own compiled kernel, with the asymptotic form the one intermediate."""

from itertools import batched

import mlx.core as mx
import numpy as np
from kbench import setup

TWO_OVER_PI = 0.636619772  # 2 / pi
QUARTER_PI = 0.785398164  # pi / 4
NUMERATOR = (57568490574.0, -13362590354.0, 651619640.7, -11214424.18, 77392.33017, -184.9052456)
DENOMINATOR = (57568490411.0, 1029532985.0, 9494680.718, 59272.64853, 267.8532712, 1.0)
P = (1.0, -0.1098628627e-2, 0.2734510407e-4, -0.2073370639e-5, 0.2093887211e-6)
Q = (-0.1562499995e-1, 0.1430488765e-3, -0.6911147651e-5, 0.7621095161e-6, -0.934935152e-7)


def _estrin(t: mx.array, coefficients: tuple[float, ...]) -> mx.array:
    """The polynomial in `t`, coefficients lowest degree first, as a tree of depth log2 of its degree."""
    terms = [
        pair[0] + pair[1] * t if len(pair) == 2 else mx.array(pair[0])
        for pair in batched(coefficients, 2, strict=False)
    ]
    power = t * t
    while len(terms) > 1:
        terms = [pair[0] + power * pair[1] if len(pair) == 2 else pair[0] for pair in batched(terms, 2, strict=False)]
        power = power * power
    return terms[0]


@mx.compile
def _asymptotic(x: mx.array) -> mx.array:
    ax = mx.abs(x)
    inverse_square = 64.0 / (
        x * x
    )  # (8 / x)^2 without the absolute value, so the polynomials stay inside the fusion depth
    phase = ax - QUARTER_PI
    return mx.sqrt(TWO_OVER_PI / ax) * (
        mx.cos(phase) * _estrin(inverse_square, P) - 8.0 / ax * mx.sin(phase) * _estrin(inverse_square, Q)
    )


@mx.compile
def _chosen(x: mx.array, far: mx.array) -> mx.array:
    y = x * x
    return mx.where(mx.abs(x) < 8.0, _estrin(y, NUMERATOR) / _estrin(y, DENOMINATOR), far)


def j0(x: mx.array) -> mx.array:
    out = _chosen(x, _asymptotic(x))
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(j0)(mx.array(x))))
