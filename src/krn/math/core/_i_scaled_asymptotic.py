from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _i_scaled_asymptotic[F: fp](x: F, mu: F) -> F:
    """e**-x I_nu(x) for x above 88, with mu = 4 nu**2: (1 / sqrt(2 pi x)) times the sum over k of the k-th term of the
    expansion, whose ratio to the term before is ((2k-1)**2 - mu) / (8 k x), 25 terms."""
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 26):
        term = term * (mu * -1.0 + (2 * k - 1) * (2 * k - 1)) / (8 * k) / x
        total = total + term
    return total / math.sqrt(x) / 2.5066282746310005
