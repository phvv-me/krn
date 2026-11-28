from ._base import fp, i32, operation
from ._laguerre import _laguerre


@operation
def laguerre[F: fp](n: i32 | int, x: F) -> F:
    """The Laguerre polynomial L_n(x); scipy's eval_laguerre(n, x)."""
    return _laguerre(n, x)
