from ._base import fp, i32, operation
from ._chebyshev import _chebyshev


@operation
def sh_chebyt[F: fp](n: i32 | int, x: F) -> F:
    """The shifted Chebyshev polynomial of the first kind T_n(2x - 1); scipy's eval_sh_chebyt(n, x)."""
    return _chebyshev(n, 2.0 * x - 1.0, 1)
