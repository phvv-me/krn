from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp


@operation
def _legendre_root[F: fp](n: i32 | int, nf: F, k: F) -> F:
    """The k-th ascending zero of P_n: Tricomi's guess -cos((k + 3/4) pi / (n + 1/2)), then eight Newton steps, each
    dividing P_n by its slope n (x P_n - P_(n-1)) / (x**2 - 1)."""
    x = -math.cos(3.141592653589793 * (k + 0.75) / (nf + 0.5))
    for _ in range(8):
        p = math.legendre(n, x)
        q = math.legendre(n - 1, x)
        x = x - p * (x * x - 1.0) / (nf * (x * p - q))
    return x
