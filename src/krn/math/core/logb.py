from ._base import fp, math, operation


@operation
def logb[F: fp](x: F) -> F:
    """The unbiased exponent of x as a float: floor(log2 |x|). Zero gives minus infinity, infinity gives infinity and
    NaN gives NaN, as C's logb does."""
    _, exponent = math.frexp(x)
    return x * 0.0 - math.inf if x == 0.0 else (exponent - 1).to(x.dtype) if math.isfinite(x) else x * x
