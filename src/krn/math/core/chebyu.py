from ._base import fp, i32, operation
from ._chebyshev import _chebyshev


@operation
def chebyu[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial of the second kind U_n(x); scipy's eval_chebyu(n, x)."""
    return _chebyshev(n, x, 2)
