from ._base import Unary, fp, math, operation


@Unary
@operation
def ndtri_exp[F: fp](y: F) -> F:
    """The inverse of log_ndtr: ndtri(exp(y)) for y <= 0, and minus infinity at minus infinity."""
    x = -math.sqrt(-2.0 * y)
    for _ in range(4):
        x = x - (math.log_ndtr(x) - y) * 1.2533141373155001 * math.erfcx(-x * 0.7071067811865476)
    lower = x if (y < -8.0) and (y > -math.inf) else math.ndtri(math.exp(y))
    return lower if y < -0.6931471805599453 else -math.ndtri(-math.expm1(y))
