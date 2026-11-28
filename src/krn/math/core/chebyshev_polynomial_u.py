from ._base import fp, i32, operation
from ._chebyshev_u import _chebyshev_u


@operation
def chebyshev_polynomial_u[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_u: U_n(x), with torch's argument order."""
    return _chebyshev_u(n, x)
