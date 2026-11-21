from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._hermite_next import _hermite_next
from ._hermite_start import _hermite_start


@operation
def _hermite_christoffel[F: fp](n: i32 | int, x: F) -> F:
    """The Gauss-Hermite weight 1 / sum over k < n of p_k(x)**2, Christoffel's formula for the orthonormal functions."""
    previous = x * 0.0
    current = _hermite_start(x)
    k = x * 0.0
    total = x * 0.0
    for _ in range(n):
        total = total + current * current
        following = _hermite_next(k, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return 1.0 / total
