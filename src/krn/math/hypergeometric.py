"""The confluent and Gauss hypergeometric functions of scipy.special, as plain krn code over fixed-count power series.
hyp1f1 uses Kummer's transformation for negative arguments, so every term of its series is positive; hyp2f1 uses
Pfaff's transformation for z below -1/2, and its series converges for z below one. Each docstring states its domain
and its measured error."""

from krn import math
from krn._internals.operation import operation
from krn.types.numbers.floating import fp


@operation
def _series_0f1[F: fp](b: F, z: F) -> F:
    """The sum over n of z**n / ((b)_n n!), by 300 fixed terms: the confluent series 0F1(; b; z)."""
    term = z * 0.0 + 1.0
    total = term
    index = z * 0.0
    for _ in range(300):
        term = term * z / ((b + index) * (index + 1.0))
        total = total + term
        index = index + 1.0
    return total


@operation
def _series_1f1[F: fp](a: F, b: F, x: F) -> F:
    """The sum over n of (a)_n x**n / ((b)_n n!), by 300 fixed terms: the Kummer series 1F1(a; b; x), for x >= 0."""
    term = x * 0.0 + 1.0
    total = term
    index = x * 0.0
    for _ in range(300):
        term = term * (a + index) * x / ((b + index) * (index + 1.0))
        total = total + term
        index = index + 1.0
    return total


@operation
def _series_2f1[F: fp](a: F, b: F, c: F, z: F) -> F:
    """The sum over n of (a)_n (b)_n z**n / ((c)_n n!), by 600 fixed terms: the Gauss series, for |z| below one."""
    term = z * 0.0 + 1.0
    total = term
    index = z * 0.0
    for _ in range(600):
        term = term * (a + index) * (b + index) * z / ((c + index) * (index + 1.0))
        total = total + term
        index = index + 1.0
    return total


@operation
def hyp0f1[F: fp](b: F, z: F) -> F:
    """The confluent hypergeometric limit function 0F1(; b; z) = sum over n of z**n / ((b)_n n!), for b that is not a
    non-positive integer. The series has no cancellation for z >= 0; for a large negative z the alternating terms cancel
    and no accuracy is claimed below about -20. Measured on apple_m4 in float32 against scipy float64 over b in
    [0.5, 10] and z in [-8, 8]: relative error 5.7e-5; the test bound is relative 1e-4 with an absolute floor of
    1e-6."""
    return _series_0f1(b, z)


@operation
def hyp1f1[F: fp](a: F, b: F, x: F) -> F:
    """The confluent hypergeometric function 1F1(a; b; x), for b that is not a non-positive integer. For x below zero
    Kummer's transformation 1F1(a; b; x) = exp(x) 1F1(b - a; b; -x) keeps the terms positive. Measured on apple_m4 in
    float32 against scipy float64 over a in [0.2, 5], b in [0.5, 6], x in [-10, 10]: relative error 5.4e-5; the test
    bound is relative 1e-4 with an absolute floor of 1e-6."""
    positive = _series_1f1(a, b, math.where(x < 0.0, x * 0.0 - x, x))
    negative = math.exp(x) * _series_1f1(b - a, b, math.where(x < 0.0, x * 0.0 - x, x))
    return math.where(x < 0.0, negative, positive)


@operation
def hyp2f1[F: fp](a: F, b: F, c: F, z: F) -> F:
    """The Gauss hypergeometric function 2F1(a, b; c; z), for z below one and c that is not a non-positive integer. For
    z below -1/2 Pfaff's transformation (1 - z)**-a 2F1(a, c - b; c; z / (z - 1)) brings the argument into (0, 2/3].
    The fixed 600-term series is summed for z up to 0.9; above 0.9 the result is NaN, since the series is not summed to
    precision there. Measured on apple_m4 in float32 against scipy float64 over a in [0.2, 5], b and c in [0.5, 6],
    z in [-4, 0.9]: relative error 8.4e-4; the test bound is relative 2e-3 with an absolute floor of 1e-6."""
    direct = _series_2f1(a, b, c, math.where(z < -0.5, z * 0.0, z))
    pfaff_z = math.where(z < -0.5, z / (z - 1.0), z * 0.0)
    pfaff = math.exp(-a * math.log(1.0 - z)) * _series_2f1(a, c - b, c, pfaff_z)
    value = math.where(z < -0.5, pfaff, direct)
    return math.where(z <= 0.9, value, math.nan)


@operation
def hyperu[F: fp](a: F, b: F, z: F) -> F:
    """Tricomi's confluent hypergeometric function U(a, b, z), for a > 0 and z > 0, by its integral (DLMF 13.4.4):
    U = exp(-gammaln(a)) integral over t > 0 of exp(-z t) t**(a - 1) (1 + t)**(b - a - 1). With t = exp(u) the integrand
    is exp(e(u)) with e(u) = a u - z exp(u) + c softplus(u), c = b - a - 1, whose mode moves with b and z, so the grid
    is centred on the mode, found by bisection on e'(u) = a + c expit(u) - z exp(u). The grid runs 40 / a + 12 below
    the mode and past the point where z exp(u) is about 60, with 320 trapezoid points: the error is about
    exp(-2 pi**2 / h) for the step h relative to the width of the integrand. The terms are e(u) - e(mode), all at most
    zero, so nothing cancels. NaN outside a > 0 and z > 0. Measured in float32 against scipy float64 over a in
    [0.5, 20], b in [-2, 10] and z in [0.25, 100], corners included: maximum relative error 4.7e-6 on apple_m4 and on
    neon; the test bound is relative 1e-5 with an absolute floor of 1e-6. Outside that box the formula holds but is
    unmeasured."""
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
    far = math.log(60.0 / z)
    low = peak - (40.0 / a + 12.0)
    high = math.where(peak > far, peak, far) + 2.0
    step = (high - low) / 320.0
    peak_exponent = a * peak - z * math.exp(peak) + c * math.softplus(peak)
    total = a * 0.0
    index = a * 0.0
    for _ in range(321):
        u = low + index * step
        total = total + math.exp(a * u - z * math.exp(u) + c * math.softplus(u) - peak_exponent)
        index = index + 1.0
    value = math.exp(peak_exponent - math.gammaln(a)) * step * total
    return math.where((a > 0.0) and (z > 0.0), value, math.nan)
