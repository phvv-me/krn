from ._base import fp, math, operation


@operation
def hyperu[F: fp](a: F, b: F, z: F) -> F:
    """Tricomi's confluent hypergeometric function U(a, b, z), for a > 0 and z > 0, by its integral (DLMF 13.4.4): U =
    exp(-gammaln(a)) integral over t > 0 of exp(-z t) t**(a - 1) (1 + t)**(b - a - 1)."""
    c = b - a - 1.0
    top = math.log((a + math.abs(c) + 1.0) / z) + 10.0
    low_bound = top * 0.0 - 60.0
    high_bound = top
    for _ in range(64):
        middle = (low_bound + high_bound) * 0.5
        slope = a + c * math.expit(middle) - z * math.exp(middle)
        low_bound = middle if slope > 0.0 else low_bound
        high_bound = high_bound if slope > 0.0 else middle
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
    positive = value if a > 0.0 else math.where(a == 0.0, 1.0, math.nan)
    at_zero = math.where(
        a > 0.0,
        math.where(b < 1.0, math.gamma(1.0 - b) / math.gamma(a - b + 1.0), math.inf),
        1.0,
    )
    return positive if z > 0.0 else math.where((z == 0.0) and (a >= 0.0), at_zero, math.nan)
