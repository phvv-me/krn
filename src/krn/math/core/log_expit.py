from ._base import Unary, fp, math, operation


@Unary
@operation
def log_expit[F: fp](x: F) -> F:
    """log(expit(x)) = -softplus(-x), finite for every finite x, so the far lower tail keeps its digits."""
    return -math.softplus(-x)
