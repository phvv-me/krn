from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def pdtr[F: fp](k: F, m: F) -> F:
    """The Poisson cumulative distribution of mean m at k, with k floored; NaN below k = 0 (scipy pdtr)."""
    kf = math.floor(k)
    return math.where(kf < 0.0, math.nan, math.gammaincc(kf + 1.0, m))
