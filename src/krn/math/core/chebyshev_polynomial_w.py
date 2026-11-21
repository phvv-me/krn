from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_w import _chebyshev_w


@operation
def chebyshev_polynomial_w[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_w: W_n(x), the fourth kind, with torch's argument order."""
    return _chebyshev_w(n, x)
