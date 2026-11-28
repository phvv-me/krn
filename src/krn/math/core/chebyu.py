from ._base import fp, i32, operation
from ._chebyshev_u import _chebyshev_u


@operation
def chebyu[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial of the second kind U_n(x); scipy's eval_chebyu(n, x)."""
    return _chebyshev_u(n, x)
