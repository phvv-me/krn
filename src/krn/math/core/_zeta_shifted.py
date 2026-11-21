from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _zeta_shifted[F: fp](s: F, q: F) -> F:
    """Hurwitz zeta for s > 1 and q > 0 by Euler-Maclaurin: nine explicit terms, the integral and boundary terms at
    q + 9, and six Bernoulli corrections (B2 to B12)."""
    total = q * 0.0
    count = q * 0.0
    for _ in range(9):
        total = total + math.exp(-s * math.log(q + count))
        count = count + 1.0
    base = q + 9.0
    log_base = math.log(base)
    weight = math.exp(-s * log_base)
    inverse = 1.0 / base
    squared = inverse * inverse
    rising = s
    scale = weight * inverse
    tail = 0.08333333333333333 * rising * scale
    rising = rising * (s + 1.0) * (s + 2.0)
    scale = scale * squared
    tail = tail - 0.001388888888888889 * rising * scale
    rising = rising * (s + 3.0) * (s + 4.0)
    scale = scale * squared
    tail = tail + 0.0000330687830687831 * rising * scale
    rising = rising * (s + 5.0) * (s + 6.0)
    scale = scale * squared
    tail = tail - 8.267195767195767e-7 * rising * scale
    rising = rising * (s + 7.0) * (s + 8.0)
    scale = scale * squared
    tail = tail + 2.08767569878681e-8 * rising * scale
    rising = rising * (s + 9.0) * (s + 10.0)
    scale = scale * squared
    tail = tail - 5.28419e-10 * rising * scale
    return total + math.exp((1.0 - s) * log_base) / (s - 1.0) + weight * 0.5 + tail
