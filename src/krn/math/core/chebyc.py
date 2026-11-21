from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_t import _chebyshev_t


@operation
def chebyc[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial C_n(x) = 2 T_n(x / 2), the scipy convention; scipy's eval_chebyc(n, x)."""
    return 2.0 * _chebyshev_t(n, x * 0.5)
