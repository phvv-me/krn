"""Special function folder E2 in MLX: ndtr, the standard normal distribution function, as erfc(-x / sqrt 2) / 2, erfc by
the Chebyshev fit of Numerical Recipes (erfcc, fractional error below 1.2e-7), since MLX has neither. The whole graph
is deeper than `mx.compile` fuses, so it runs as two compiled kernels, the polynomial and the rest, with one
intermediate between them: left to itself, the compiler cut it into several."""

from itertools import batched

import mlx.core as mx
import numpy as np
from kbench import setup

SQRT_HALF = 0.7071067811865476  # 1 / sqrt 2
CHEBYSHEV = (
    -1.26551223,
    1.00002368,
    0.37409196,
    0.09678418,
    -0.18628806,
    0.27886807,
    -1.13520398,
    1.48851587,
    -0.82215223,
    0.17087277,
)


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
def _chebyshev(x: mx.array) -> mx.array:
    return _estrin(1.0 / (1.0 + 0.5 * mx.abs(x * SQRT_HALF)), CHEBYSHEV)


@mx.compile
def _distribution(x: mx.array, polynomial: mx.array) -> mx.array:
    z = mx.abs(x * SQRT_HALF)
    half_tail = 0.5 * mx.exp(polynomial - z * z) / (1.0 + 0.5 * z)
    return mx.where(x <= 0, half_tail, 1.0 - half_tail)


def ndtr(x: mx.array) -> mx.array:
    out = _distribution(x, _chebyshev(x))
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(ndtr)(mx.array(x))))
