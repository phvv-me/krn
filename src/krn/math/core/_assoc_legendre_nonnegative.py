from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp


@operation
def _assoc_legendre_nonnegative[F: fp](n: i32 | int, m: i32 | int, x: F, root: F) -> F:
    """P_n^m(x) for m >= 0, where root = (1 - x**2)**(1/2) is passed in so that an angle supplies its sine without
    the cancellation of 1 - cos**2: the diagonal (-1)**m (2m - 1)!! root**m, then the recurrence in n,
    (k - m) P_k = (2k - 1) x P_(k-1) - (k + m - 1) P_(k-2). Zero for m > n."""
    diagonal = x * 0.0 + 1.0
    odd = x * 0.0 + 1.0
    order = x * 0.0
    for _ in range(m):
        diagonal = diagonal * (-odd) * root
        odd = odd + 2.0
        order = order + 1.0
    previous = diagonal
    current = x * (2.0 * order + 1.0) * diagonal
    index = order + 2.0
    for _ in range(n - m - 1):
        following = (x * (2.0 * index - 1.0) * current - (index + order - 1.0) * previous) / (index - order)
        previous = current
        current = following
        index = index + 1.0
    value = math.where(n == m, diagonal, current)
    return math.where(m > n, x * 0.0, value)
