from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def hyperu[F: fp](a: F, b: F, z: F) -> F:
    """Tricomi's confluent hypergeometric function U(a, b, z), for a > 0 and z > 0, by its integral (DLMF 13.4.4):
    U = exp(-gammaln(a)) integral over t > 0 of exp(-z t) t**(a - 1) (1 + t)**(b - a - 1). With t = exp(u) the integrand
    is exp(e(u)) with e(u) = a u - z exp(u) + c softplus(u), c = b - a - 1, whose mode is found by bisection on
    e'(u) = a + c expit(u) - z exp(u). The substitution u = mode + sinh(theta) makes both tails decay
    double-exponentially in theta, so no grid has to reach 40 / a below the mode (the left tail of t**(a - 1) decays
    only like exp(a u)), and 641 trapezoid points on theta in [-9, 9] resolve the bump. The exponents e(u) - e(mode)
    are at most zero, so nothing cancels. NaN outside a > 0 and z > 0. Measured against mpmath over the study's sample
    (a in (0.05, 8), b in (-4, 4), z in (0.05, 8)): maximum relative error 4e-6 in float32 on apple_m4 and neon, and
    6e-15 in float64 on neon; the test bound is relative 1e-5 with an absolute floor of 1e-6. At a = 0 it is one
    (DLMF 13.2.7). At z = 0 it is Gamma(1 - b) / Gamma(a - b + 1) for b below one, infinity for b at least one and
    a above zero, and one at a = 0 for every b, the limit, where SciPy gives an infinity for b above one (owner,
    2026-11-18: an edge takes the limit where SciPy's value is a quirk); NaN for z below zero and a below zero."""
    c = b - a - 1.0
    top = math.log((a + math.abs(c) + 1.0) / z) + 10.0
    low_bound = top * 0.0 - 60.0
    high_bound = top
    for _ in range(64):
        middle = (low_bound + high_bound) * 0.5
        slope = a + c * math.expit(middle) - z * math.exp(middle)
        low_bound = math.where(slope > 0.0, middle, low_bound)
        high_bound = math.where(slope > 0.0, high_bound, middle)
    peak = (low_bound + high_bound) * 0.5
    peak_exponent = a * peak - z * math.exp(peak) + c * math.softplus(peak)
    step = a * 0.0 + 0.028125
    total = a * 0.0
    index = a * 0.0
    for _ in range(641):
        theta = (index - 320.0) * step
        u = peak + math.sinh(theta)
        total = total + math.exp(a * u - z * math.exp(u) + c * math.softplus(u) - peak_exponent) * math.cosh(theta)
        index = index + 1.0
    value = math.exp(peak_exponent - math.gammaln(a)) * step * total
    positive = math.where(a > 0.0, value, math.where(a == 0.0, 1.0, math.nan))
    at_zero = math.where(
        a > 0.0,
        math.where(b < 1.0, math.gamma(1.0 - b) / math.gamma(a - b + 1.0), math.inf),
        1.0,  # U(0, b, z) is one for every b and z, so one is the limit where SciPy gives an infinity
    )
    return math.where(z > 0.0, positive, math.where((z == 0.0) and (a >= 0.0), at_zero, math.nan))
