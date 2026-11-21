from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def nbdtr[F: fp](k: F, n: F, p: F) -> F:
    """The negative binomial cumulative distribution: the probability of at most k failures before n successes of
    probability p, with k floored; NaN below k = 0 and for a non-positive n (scipy nbdtr)."""
    kf = math.floor(k)
    return math.where((kf < 0.0) or (n <= 0.0), math.nan, math.betainc(n, kf + 1.0, p))
