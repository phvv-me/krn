from ._base import fp, i32, math, operation


@operation
def ilogb[F: fp](x: F) -> i32:
    """The unbiased exponent of x as an integer: floor(log2 |x|) for a finite nonzero x. Zero gives INT_MIN, and
    infinity and NaN give INT_MAX, the glibc values, since C leaves them to the implementation."""
    _, exponent = math.frexp(x)
    low = exponent * 0 - 2147483647 - 1
    high = exponent * 0 + 2147483647
    return low if x == 0.0 else exponent - 1 if math.isfinite(x) else high
