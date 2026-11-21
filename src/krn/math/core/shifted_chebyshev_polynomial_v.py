from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_v import _chebyshev_v


@operation
def shifted_chebyshev_polynomial_v[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_v: V_n(2x - 1), with torch's argument order."""
    return _chebyshev_v(n, 2.0 * x - 1.0)
