from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._laguerre_next import _laguerre_next
from ._laguerre_start import _laguerre_start


@operation
def _laguerre_p[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The orthonormal generalized Laguerre function p_n(x) for the weight x**alpha e**(-x)."""
    previous = x * 0.0
    current = _laguerre_start(alpha, x)
    k = x * 0.0
    for _ in range(n):
        following = _laguerre_next(k, alpha, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return current
