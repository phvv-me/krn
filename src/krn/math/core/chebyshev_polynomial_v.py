from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_v import _chebyshev_v


@operation
def chebyshev_polynomial_v[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_v: V_n(x), the third kind, with torch's argument order."""
    return _chebyshev_v(n, x)
