from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._leading_power import _leading_power
from ._past import _past
from ._zero_like import _zero_like


@operation
def _chebyshev_w[F: fp](n: i32 | int, x: F) -> F:
    """W_n(x), the Chebyshev polynomial of the fourth kind: W_0 = 1, W_1 = 2 x + 1, the recurrence of T_n."""
    one = _zero_like(x) + 1.0
    previous = one
    current = 2.0 * x + 1.0
    for _ in range(n - 1):
        following = 2.0 * x * current - previous
        previous = current
        current = following
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    reached = (infinite if x == x else current) if x - x != 0.0 else _past(infinite, current)
    return zero if n < 0 else zero + 1.0 if n == 0 else reached
