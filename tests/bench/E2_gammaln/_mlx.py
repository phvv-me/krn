"""Special function folder E2 in MLX: the log of the gamma function, which MLX lacks: every x is shifted by three,
lgamma(x) = lgamma(x + 3) - log(x (x + 1) (x + 2)), which needs no branch, then Stirling's series in Estrin's form,
which `mx.compile` fuses into one kernel where Horner's deeper chain splits into several."""

from itertools import batched

import mlx.core as mx
import numpy as np
from kbench import setup

HALF_LOG_TAU = 0.9189385332046728  # log(2 pi) / 2
STIRLING = (1 / 12, -1 / 360, 1 / 1260, -1 / 1680, 1 / 1188)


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
def _gammaln(x: mx.array) -> mx.array:
    y = x + 3.0
    r = 1.0 / y
    stirling = (y - 0.5) * mx.log(y) - y + HALF_LOG_TAU + r * _estrin(r * r, STIRLING)
    return stirling - mx.log(x * (x + 1.0) * (x + 2.0))


def gammaln(x: mx.array) -> mx.array:
    out = _gammaln(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(gammaln)(mx.array(x))))
