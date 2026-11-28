"""Special function folder E2 in MLX: the modified Bessel function I0, which MLX lacks, by the polynomials of Abramowitz
and Stegun 9.8.1 and 9.8.2 (relative error below 5e-7): a polynomial in (x / 3.75)^2 below 3.75, and e^|x| / sqrt|x|
times one in 3.75 / |x| above, both on every element and one chosen after. Each polynomial is in Estrin's form, which
`mx.compile` fuses into one kernel where Horner's deeper chain splits into seven."""

from itertools import batched

import mlx.core as mx
import numpy as np
from kbench import setup

NEAR = (1.0, 3.5156229, 3.0899424, 1.2067492, 0.2659732, 0.0360768, 0.0045813)
FAR = (0.39894228, 0.01328592, 0.00225319, -0.00157565, 0.00916281, -0.02057706, 0.02635537, -0.01647633, 0.00392377)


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
def _i0(x: mx.array) -> mx.array:
    ax = mx.abs(x)
    near = _estrin(mx.square(x / 3.75), NEAR)
    far = mx.exp(ax) * mx.rsqrt(ax) * _estrin(3.75 / ax, FAR)
    return mx.where(ax < 3.75, near, far)


def i0(x: mx.array) -> mx.array:
    out = _i0(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(i0)(mx.array(x))))
