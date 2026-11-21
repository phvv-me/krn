from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_u import _chebyshev_u


@operation
def chebyu[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial of the second kind U_n(x); scipy's eval_chebyu(n, x)."""
    return _chebyshev_u(n, x)
