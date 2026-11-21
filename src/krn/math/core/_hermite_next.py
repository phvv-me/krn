from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _hermite_next[F: fp](k: F, x: F, current: F, previous: F) -> F:
    """The orthonormal Hermite recurrence p_(k+1) = (x p_k - sqrt(k / 2) p_(k-1)) / sqrt((k + 1) / 2), from
    p_(-1) = 0."""
    return (x * current - math.sqrt(k * 0.5) * previous) / math.sqrt((k + 1.0) * 0.5)
