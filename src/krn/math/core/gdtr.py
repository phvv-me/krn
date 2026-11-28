from ._base import fp, math, operation


@operation
def gdtr[F: fp](a: F, b: F, x: F) -> F:
    """The gamma cumulative distribution with rate a and shape b at x: the incomplete gamma of shape b at a x, and NaN
    for a negative x (scipy gdtr)."""
    return math.where(x < 0.0, math.nan, math.gammainc(b, a * x))
