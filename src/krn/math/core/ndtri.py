from ._base import Unary, fp, math, operation


@Unary
@operation
def ndtri[F: fp](p: F) -> F:
    """The inverse of ndtr: the x with Phi(x) = p, for 0 <= p <= 1; p = 0 gives minus infinity, p = 1 gives infinity,
    and any other argument gives NaN. It is -sqrt(2) erfcinv(2 p)."""
    return -1.4142135623730951 * math.erfcinv(2.0 * p)
