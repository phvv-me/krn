from ._base import fp, i32, operation
from ._chebyshev_u import _chebyshev_u


@operation
def sh_chebyu[F: fp](n: i32 | int, x: F) -> F:
    """The shifted Chebyshev polynomial of the second kind U_n(2x - 1); scipy's eval_sh_chebyu(n, x)."""
    return _chebyshev_u(n, 2.0 * x - 1.0)
