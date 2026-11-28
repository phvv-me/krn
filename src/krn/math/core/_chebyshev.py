from ._base import fp, i32, operation
from ._leading_power import _leading_power
from ._past import _past
from ._zero_like import _zero_like


@operation
def _chebyshev[F: fp](n: i32 | int, x: F, kind: int) -> F:
    """The Chebyshev polynomial of degree n and of the first, second, third or fourth kind (T, U, V, W), `kind` 1 to 4:
    the degree 0 is 1, the degree 1 is x, 2 x, 2 x - 1 or 2 x + 1 by kind, and each next one is 2 x times the last
    minus the one before."""
    one = _zero_like(x) + 1.0
    previous = one
    current = x if kind == 1 else 2.0 * x if kind == 2 else 2.0 * x - 1.0 if kind == 3 else 2.0 * x + 1.0
    for _ in range(n - 1):
        following = 2.0 * x * current - previous
        previous = current
        current = following
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    reached = (infinite if x == x else current) if x - x != 0.0 else _past(infinite, current)
    return zero if n < 0 else zero + 1.0 if n == 0 else reached
