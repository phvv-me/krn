from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def dawsn[F: fp](x: F) -> F:
    """Dawson's integral F(x) = exp(-x**2) integral of exp(t**2) from 0 to x, odd in x: the Maclaurin series
    sum of (-1)**n 2**n x**(2n+1) / (2n+1)!! below 0.5 in magnitude, and Rybicki's method above it, a thirteen-term sum
    of exponentials at nodes spaced 0.5 apart, with the node nearest to x removed by its exponent. The step 0.25 puts
    the aliasing error exp(-(pi/0.5)**2) below double precision. Measured against mpmath over x in [-8, 8]: relative
    error 4.4e-7 in float32 on apple_m4 and 7.2e-16 in float64 on neon; the test bound is relative 2e-6, with no
    absolute floor."""
    magnitude = math.abs(x)
    x2 = x * x
    series = x
    term = x
    index = x * 0.0 + 1.0
    for _ in range(13):
        term = term * (-2.0 * x2 / (2.0 * index + 1.0))
        series = series + term
        index = index + 1.0
    n0 = 2.0 * math.floor(2.0 * magnitude + 0.5)
    offset = magnitude - n0 * 0.25
    e1 = math.exp(0.5 * offset)
    e2 = e1 * e1
    d1 = n0 + 1.0
    d2 = d1 - 2.0
    total = x * 0.0
    index = x * 0.0
    for _ in range(13):
        weight = math.exp(-(2.0 * index + 1.0) * (2.0 * index + 1.0) * 0.0625)
        total = total + weight * (e1 / d1 + 1.0 / (d2 * e1))
        d1 = d1 + 2.0
        d2 = d2 - 2.0
        e1 = e1 * e2
        index = index + 1.0
    sign = math.where(x < 0.0, x * 0.0 - 1.0, x * 0.0 + 1.0)
    rybicki = sign * 0.5641895835477563 * math.exp(-offset * offset) * total
    return math.where(magnitude < 0.5, series, rybicki)
