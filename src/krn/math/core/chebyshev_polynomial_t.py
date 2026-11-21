from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_t import _chebyshev_t


@operation
def chebyshev_polynomial_t[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_t: T_n(x), the operand first and the degree second, as torch takes them."""
    return _chebyshev_t(n, x)
