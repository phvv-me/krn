from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def bdtrc[F: fp](k: F, n: F, p: F) -> F:
    """The binomial survival function, the probability of more than k successes, with k floored; one below k = 0, NaN
    above n and for p outside [0, 1] (scipy bdtrc), and zero at k = n."""
    kf = math.floor(k)
    value = math.where(kf < 0.0, 1.0, math.where(kf >= n, 0.0, math.betainc(kf + 1.0, n - kf, p)))
    return math.where((kf > n) or (p < 0.0) or (p > 1.0), math.nan, value)
