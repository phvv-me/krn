from ._base import fp, i32, operation
from .genlaguerre import genlaguerre


@operation
def assoc_laguerre[F: fp](x: F, n: i32 | int, k: F) -> F:
    """The associated Laguerre polynomial L_n^(k)(x), as scipy.special.assoc_laguerre: genlaguerre with alpha = k, in
    scipy's argument order. Measured against scipy on n <= 5 and x in [-2, 6]: relative 1.5e-6 in float32."""
    return genlaguerre(n, k, x)
