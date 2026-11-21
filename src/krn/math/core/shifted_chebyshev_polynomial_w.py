from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_w import _chebyshev_w


@operation
def shifted_chebyshev_polynomial_w[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_w: W_n(2x - 1), with torch's argument order."""
    return _chebyshev_w(n, 2.0 * x - 1.0)
