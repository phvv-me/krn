from ._base import fp, math, operation


@operation
def pdtrc[F: fp](k: F, m: F) -> F:
    """The Poisson survival function of mean m at k, with k floored; NaN below k = 0 (scipy pdtrc)."""
    kf = math.floor(k)
    return math.where(kf < 0.0, math.nan, math.gammainc(kf + 1.0, m))
