from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _laguerre_next[F: fp](k: F, alpha: F, x: F, current: F, previous: F) -> F:
    """The orthonormal generalized Laguerre recurrence
    p_(k+1) = ((2k + alpha + 1 - x) p_k - sqrt(k (k + alpha)) p_(k-1)) / sqrt((k + 1)(k + alpha + 1)), the orthonormal
    form of (k + 1) L_(k+1) = (2k + alpha + 1 - x) L_k
    - (k + alpha) L_(k-1)."""
    return (((2.0 * k + alpha + 1.0) - x) * current - math.sqrt(k * (k + alpha)) * previous) / math.sqrt(
        (k + 1.0) * (k + alpha + 1.0)
    )
