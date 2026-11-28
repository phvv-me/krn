from ._base import fp, i32, operation
from ._chebyshev_w import _chebyshev_w


@operation
def chebyshev_polynomial_w[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_w: W_n(x), the fourth kind, with torch's argument order."""
    return _chebyshev_w(n, x)
