"""The confluent and Gauss hypergeometric functions of scipy.special, as plain krn code over fixed-count power series.
hyp1f1 uses Kummer's transformation for negative arguments, so every term of its series is positive; hyp2f1 uses
Pfaff's transformation for z below -1/2, and its series converges for z below one. Each docstring states its domain
and its measured error."""

from krn import math
from krn._internals.operation import operation
from krn.types.numbers.floating import fp


@operation
def _series_0f1[F: fp](b: F, z: F) -> F:
    """The sum over n of z**n / ((b)_n n!), by 300 fixed terms: the confluent series 0F1(; b; z). Each term is built
    from ratios that stay in range, so a sum too large for the type is infinity, not NaN."""
    term = z * 0.0 + 1.0
    total = term
    index = z * 0.0
    for _ in range(300):
        term = term * z / (b + index) / (index + 1.0)
        total = total + term
        index = index + 1.0
    return total


@operation
def _series_1f1[F: fp](a: F, b: F, x: F) -> F:
    """The sum over n of (a)_n x**n / ((b)_n n!), by 300 fixed terms: the Kummer series 1F1(a; b; x), for x >= 0. Each
    term is built from ratios that stay in range, so a sum too large for the type is infinity, not NaN."""
    term = x * 0.0 + 1.0
    total = term
    index = x * 0.0
    for _ in range(300):
        term = term * (a + index) * x / (b + index) / (index + 1.0)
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
def _series_2f1_long[F: fp](a: F, b: F, c: F, z: F) -> F:
    """The sum over n of (a)_n (b)_n z**n / ((c)_n n!), by 3000 fixed terms: the Gauss series for z up to 0.99, whose
    terms fall only like 0.99**n."""
    term = z * 0.0 + 1.0
    total = term
    index = z * 0.0
    for _ in range(3000):
        term = term * (a + index) * (b + index) * z / ((c + index) * (index + 1.0))
        total = total + term
        index = index + 1.0
    return total


@operation
def hyp0f1[F: fp](b: F, z: F) -> F:
    """The confluent hypergeometric limit function 0F1(; b; z) = sum over n of z**n / ((b)_n n!), for b that is not a
    non-positive integer, and infinity where the sum overflows the type. The series has no cancellation for z >= 0; for
    a large negative z the alternating terms cancel and no accuracy is claimed below about -20. Measured on apple_m4 in
    float32 against scipy float64 over b in [0.5, 10] and z in [-8, 8]: relative error 5.7e-5; the test bound is
    relative 1e-4 with an absolute floor of 1e-6."""
    return _series_0f1(b, z)


@operation
def hyp1f1[F: fp](a: F, b: F, x: F) -> F:
    """The confluent hypergeometric function 1F1(a; b; x), for b that is not a non-positive integer. For x below zero
    Kummer's transformation 1F1(a; b; x) = exp(x) 1F1(b - a; b; -x) keeps the terms positive, and a value too large for
    the type is infinity. Measured on apple_m4 in
    float32 against scipy float64 over a in [0.2, 5], b in [0.5, 6], x in [-10, 10]: relative error 5.4e-5; the test
    bound is relative 1e-4 with an absolute floor of 1e-6."""
    positive = _series_1f1(a, b, math.where(x < 0.0, x * 0.0 - x, x))
    negative = math.exp(x) * _series_1f1(b - a, b, math.where(x < 0.0, x * 0.0 - x, x))
    # at b = 0 the function has a pole, except where it is one for every b: a = 0 or x = 0, which is the limit
    constant = (b == 0.0) and ((a == 0.0) or (x == 0.0))
    return math.where(constant, 1.0, math.where(x < 0.0, negative, positive))


@operation
def hyp2f1[F: fp](a: F, b: F, c: F, z: F) -> F:
    """The Gauss hypergeometric function 2F1(a, b; c; z), for z below one and c that is not a non-positive integer; at
    z of zero it is one for every c, as in SciPy. For z below -1/2 Pfaff's transformation
    (1 - z)**-a 2F1(a, c - b; c; z / (z - 1)) brings the argument into (0, 2/3].
    For z between 0.9 and one the connection formula about z = 1 (DLMF 15.8.4) sums two series in w = 1 - z. Its gamma
    factors cancel badly, and are infinite at exact integers, so within 0.1 of an integer c - a - b Euler's
    transformation (1 - z)**(c - a - b) 2F1(c - a, c - b; c; z), summed by 3000 terms, is used instead. NaN at z of one
    or above.
    Measured on apple_m4 in float32 against scipy float64 over a in [0.2, 5], b and c in [0.5, 6], z in [-4, 0.9]:
    relative error 8.4e-4; the test bound is relative 2e-3 with an absolute floor of 1e-6. Against mpmath over the
    study's sample for z in (0.9, 0.95]: relative error 2.4e-6 in float32 and 2.8e-15 in float64; at z = 0.99 it is
    1.3e-5 in float32 and 5e-7 in float64 (the latter near c - a - b of 8)."""
    direct = _series_2f1(a, b, c, math.where(z < -0.5, z * 0.0, z))
    pfaff_z = math.where(z < -0.5, z / (z - 1.0), z * 0.0)
    pfaff = math.exp(-a * math.log(1.0 - z)) * _series_2f1(a, c - b, c, pfaff_z)
    value = math.where(z < -0.5, pfaff, direct)
    gap = c - a - b
    w = 1.0 - z
    power = math.exp(gap * math.log(w))
    first = math.gamma(c) * math.gamma(gap) / (math.gamma(c - a) * math.gamma(c - b))
    second = power * math.gamma(c) * math.gamma(-gap) / (math.gamma(a) * math.gamma(b))
    connected = first * _series_2f1(a, b, 1.0 - gap, w) + second * _series_2f1(c - a, c - b, gap + 1.0, w)
    euler = power * _series_2f1_long(c - a, c - b, c, z)
    near_one = math.where(math.abs(gap - math.round(gap)) < 0.1, euler, connected)
    return math.where(z == 0.0, 1.0, math.where(z <= 0.9, value, math.where(z < 1.0, near_one, math.nan)))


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
