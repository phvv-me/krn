from ._base import fp, operation
from .norm4d import norm4d


@operation
def rnorm4d[F: fp](a: F, b: F, c: F, d: F) -> F:
    """The reciprocal of `norm4d(a, b, c, d)`."""
    return 1.0 / norm4d(a, b, c, d)
