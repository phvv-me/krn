from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_t import _chebyshev_t


@operation
def shifted_chebyshev_polynomial_t[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_t: T_n(2x - 1), with torch's argument order."""
    return _chebyshev_t(n, 2.0 * x - 1.0)
