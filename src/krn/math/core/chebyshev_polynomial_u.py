from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_u import _chebyshev_u


@operation
def chebyshev_polynomial_u[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_u: U_n(x), with torch's argument order."""
    return _chebyshev_u(n, x)
