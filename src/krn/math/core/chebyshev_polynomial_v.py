from ._base import fp, i32, operation
from ._chebyshev import _chebyshev


@operation
def chebyshev_polynomial_v[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_v: V_n(x), the third kind, with torch's argument order."""
    return _chebyshev(n, x, 3)
