from ._base import fp, i32, operation
from ._chebyshev_u import _chebyshev_u


@operation
def chebys[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial S_n(x) = U_n(x / 2), the scipy convention; scipy's eval_chebys(n, x)."""
    return _chebyshev_u(n, x * 0.5)
