"""Special function folder E2 in MLX: digamma, which MLX lacks: every x is shifted by three, psi(x) = psi(x + 3) - (3x^2
+ 6x + 2) / (x (x + 1) (x + 2)), which needs no branch, then the asymptotic series in 1 / x^2 (Abramowitz and Stegun
6.3.18) in Estrin's form, which `mx.compile` fuses into one kernel where Horner's deeper chain splits into several."""

from itertools import batched

import mlx.core as mx
import numpy as np
from kbench import setup

SERIES = (1 / 12, -1 / 120, 1 / 252, -1 / 240, 1 / 132, -691 / 32760)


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
def _digamma(x: mx.array) -> mx.array:
    shift = (3.0 * x * x + 6.0 * x + 2.0) / (x * (x + 1.0) * (x + 2.0))
    y = x + 3.0
    r = 1.0 / (y * y)
    return mx.log(y) - 0.5 / y - r * _estrin(r, SERIES) - shift


def digamma(x: mx.array) -> mx.array:
    out = _digamma(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(digamma)(mx.array(x))))
