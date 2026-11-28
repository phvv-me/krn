"""Special function folder E2 in MLX: the Bessel function J1, which MLX lacks, by the forms of Numerical Recipes
(bessj1): x times a rational function of x^2 below 8, and the asymptotic form sqrt(2 / (pi x)) (P cos(x - 3 pi / 4) -
(8 / x) Q sin(x - 3 pi / 4)) with the sign of x above. Both forms together take more constants than `mx.compile`
fuses into one kernel, so each is its own compiled kernel, with the asymptotic form the one intermediate."""

from itertools import batched

import mlx.core as mx
import numpy as np
from kbench import setup

TWO_OVER_PI = 0.636619772  # 2 / pi
THREE_QUARTER_PI = 2.356194491  # 3 pi / 4
NUMERATOR = (72362614232.0, -7895059235.0, 242396853.1, -2972611.439, 15704.48260, -30.16036606)
DENOMINATOR = (144725228442.0, 2300535178.0, 18583304.74, 99447.43394, 376.9991397, 1.0)
P = (1.0, 0.183105e-2, -0.3516396496e-4, 0.2457520174e-5, -0.240337019e-6)
Q = (0.04687499995, -0.2002690873e-3, 0.8449199096e-5, -0.88228987e-6, 0.105787412e-6)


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
    phase = ax - THREE_QUARTER_PI
    scale = mx.sign(x) * mx.sqrt(TWO_OVER_PI / ax)
    return scale * (mx.cos(phase) * _estrin(inverse_square, P) - 8.0 / ax * mx.sin(phase) * _estrin(inverse_square, Q))


@mx.compile
def _chosen(x: mx.array, far: mx.array) -> mx.array:
    y = x * x
    return mx.where(mx.abs(x) < 8.0, x * _estrin(y, NUMERATOR) / _estrin(y, DENOMINATOR), far)


def j1(x: mx.array) -> mx.array:
    out = _chosen(x, _asymptotic(x))
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(j1)(mx.array(x))))
