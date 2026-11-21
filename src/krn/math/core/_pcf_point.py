from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _pcf_kummer[F: fp](v: F, x: F) -> F:
    """D_v(x) from the Kummer representation above."""
    half = v * 0.5
    z = x * x * 0.5
    even = 1.7724538509055159 * math.rgamma((1.0 - v) * 0.5) * math.hyp1f1(-half, x * 0.0 + 0.5, z)
    odd = 2.5066282746310002 * x * math.rgamma(-half) * math.hyp1f1((1.0 - v) * 0.5, x * 0.0 + 1.5, z)
    scale = math.exp(half * 0.6931471805599453) * math.exp(-z * 0.5)
    return scale * (even - odd)


@operation
def _pcf_asymptotic[F: fp](v: F, x: F) -> F:
    """D_v(x) for large x > 0 by the asymptotic series, forty terms; x must be positive for the power x^v."""
    z2 = 2.0 * x * x
    term = x * 0.0 + 1.0
    total = term
    for s in range(40):
        step = x * 0.0 + s
        term = term * (-(2.0 * step - v) * (2.0 * step + 1.0 - v)) / ((step + 1.0) * z2)
        total = total + term
    return math.exp(-x * x * 0.25) * math.exp(v * math.log(x)) * total


@operation
def _pcf_point[F: fp](v: F, x: F, x_switch: F) -> tuple[F, F]:
    """D_v(x) and D_v'(x): the Kummer form up to x_switch, the asymptotic series above it."""
    beyond = x > x_switch
    value = math.where(beyond, _pcf_asymptotic(v, x), _pcf_kummer(v, x))
    next_value = math.where(beyond, _pcf_asymptotic(v + 1.0, x), _pcf_kummer(v + 1.0, x))
    return value, x * 0.5 * value - next_value
