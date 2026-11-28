from ._base import fp, i32, operation
from ._chebyshev_t import _chebyshev_t


@operation
def chebyc[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial C_n(x) = 2 T_n(x / 2), the scipy convention; scipy's eval_chebyc(n, x)."""
    return 2.0 * _chebyshev_t(n, x * 0.5)
