from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp


@operation
def _legendre_weight[F: fp](n: i32 | int, nf: F, x: F) -> F:
    """The Gauss weight 2 / ((1 - x**2) P_n'(x)**2) at the zero x of P_n, where
    P_n' = n (x P_n - P_(n-1)) / (x**2 - 1)."""
    p = math.legendre(n, x)
    q = math.legendre(n - 1, x)
    slope = nf * (x * p - q) / (x * x - 1.0)
    return 2.0 / ((1.0 - x * x) * slope * slope)
