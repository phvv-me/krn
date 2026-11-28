"""Special function folder E2 in MLX: the modified Bessel function I1, which MLX lacks, by the polynomials of Abramowitz
and Stegun 9.8.3 and 9.8.4 (relative error below 6e-7): x times a polynomial in (x / 3.75)^2 below 3.75, and sign(x)
e^|x| / sqrt|x| times one in 3.75 / |x| above. Each polynomial is in Estrin's form and the sign rides on a factor, so
the graph stays within the depth `mx.compile` fuses into one kernel (Horner's chain and a final select split it)."""

from itertools import batched

import mlx.core as mx
import numpy as np
from kbench import setup

NEAR = (0.5, 0.87890594, 0.51498869, 0.15084934, 0.02658733, 0.00301532, 0.00032411)
FAR = (0.39894228, -0.03988024, -0.00362018, 0.00163801, -0.01031555, 0.02282967, -0.02895312, 0.01787654, -0.00420059)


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
def _i1(x: mx.array) -> mx.array:
    ax = mx.abs(x)
    near = x * _estrin(mx.square(x / 3.75), NEAR)
    far = mx.sign(x) * mx.exp(ax) * mx.rsqrt(ax) * _estrin(3.75 / ax, FAR)
    return mx.where(ax < 3.75, near, far)


def i1(x: mx.array) -> mx.array:
    out = _i1(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(i1)(mx.array(x))))
