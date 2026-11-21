from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._leading_power import _leading_power
from ._restored import _restored
from ._zero_like import _zero_like


@operation
def _hermite_h[F: fp](n: i32 | int, x: F) -> F:
    """H_n(x), the physicists' Hermite polynomial: H_0 = 1, H_1 = 2 x, H_(k+1) = 2 x H_k - 2 k H_(k-1).

    The 2 terms are divided by 2**60 whenever the new one passes it, and the result is multiplied back
    (`_restored`), so a value past the type is the infinity of its own sign, where 2 infinite terms would give a NaN."""
    one = _zero_like(x) + 1.0
    previous = one
    current = 2.0 * x
    index = one
    scaled = _zero_like(x)
    for _ in range(n - 1):
        following = 2.0 * x * current - 2.0 * index * previous
        large = math.abs(following) > 1.152921504606847e18
        previous = math.where(large, current * 8.673617379884035e-19, current)
        current = math.where(large, following * 8.673617379884035e-19, following)
        scaled = scaled + math.where(large, 60.0, 0.0)
        index = index + 1.0
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, _leading_power(n, x), current), _restored(current, scaled))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))
