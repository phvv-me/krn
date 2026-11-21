from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_u import _chebyshev_u


@operation
def shifted_chebyshev_polynomial_u[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_u: U_n(2x - 1), with torch's argument order."""
    return _chebyshev_u(n, 2.0 * x - 1.0)
