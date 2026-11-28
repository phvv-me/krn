"""Special function folder E2 in MLX: gamma, which MLX lacks, by the Lanczos approximation with g = 7 and nine
coefficients, in one compiled kernel. The eight partial fractions are summed in pairs, a tree of depth three, since a
running sum is deeper than `mx.compile` fuses."""

from itertools import batched

import mlx.core as mx
import numpy as np
from kbench import setup

LANCZOS_BASE = 0.99999999999980993  # the Lanczos series' constant term
SQRT_TAU = 2.5066282746310002  # sqrt(2 pi)
LANCZOS = (
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


@mx.compile
def _gamma(x: mx.array) -> mx.array:
    z = x - 1.0
    fractions = [coefficient / (z + k) for k, coefficient in enumerate(LANCZOS, start=1)]
    while len(fractions) > 1:
        fractions = [pair[0] + pair[1] if len(pair) == 2 else pair[0] for pair in batched(fractions, 2, strict=False)]
    t = z + 7.5
    return SQRT_TAU * mx.power(t, z + 0.5) * mx.exp(-t) * (LANCZOS_BASE + fractions[0])


def gamma(x: mx.array) -> mx.array:
    out = _gamma(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(gamma)(mx.array(x))))
