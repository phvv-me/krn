from ._base import fp, i32, operation
from ._laguerre import _laguerre


@operation
def laguerre_polynomial_l[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.laguerre_polynomial_l: L_n(x), with torch's argument order."""
    return _laguerre(n, x)
