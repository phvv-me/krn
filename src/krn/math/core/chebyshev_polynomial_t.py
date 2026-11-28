from ._base import fp, i32, operation
from ._chebyshev import _chebyshev


@operation
def chebyshev_polynomial_t[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_t: T_n(x), the operand first and the degree second, as torch takes them."""
    return _chebyshev(n, x, 1)
