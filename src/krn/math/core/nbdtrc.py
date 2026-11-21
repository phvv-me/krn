from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def nbdtrc[F: fp](k: F, n: F, p: F) -> F:
    """The negative binomial survival function, with k floored; NaN below k = 0 and for a non-positive n (scipy
    nbdtrc)."""
    kf = math.floor(k)
    return math.where((kf < 0.0) or (n <= 0.0), math.nan, math.betainc(kf + 1.0, n, 1.0 - p))
