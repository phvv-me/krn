from ._base import fp, i32, operation
from ._chebyshev_t import _chebyshev_t


@operation
def chebyt[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial of the first kind T_n(x); scipy's eval_chebyt(n, x)."""
    return _chebyshev_t(n, x)
