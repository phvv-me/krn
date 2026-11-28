from ._base import fp, math, operation


@operation
def wrightomega[F: fp](x: F) -> F:
    """The Wright omega function, the real w > 0 with w + log(w) = x, as scipy.special.wrightomega for real x: zero at
    minus infinity, infinite at plus infinity, and omega(0) is the omega constant 0.5671432904097838."""
    w = x - math.log(x) if x > 1.5 else math.exp(x)
    for _ in range(8):
        w = w - w * (w + math.log(w) - x) / (w + 1.0)
    return x if x == math.inf else x * 0.0 if x == -math.inf else w
