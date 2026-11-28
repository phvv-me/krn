from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._leading_power import _leading_power
from ._restored import _restored
from ._zero_like import _zero_like


@operation
def _hermite_he[F: fp](n: i32 | int, x: F) -> F:
    """He_n(x), the probabilists' Hermite polynomial: He_0 = 1, He_1 = x, He_(k+1) = x He_k - k He_(k-1).

    The 2 terms are kept inside the type as those of `_hermite_h` are."""
    one = _zero_like(x) + 1.0
    previous = one
    current = x
    index = one
    scaled = _zero_like(x)
    for _ in range(n - 1):
        following = x * current - index * previous
        large = math.abs(following) > 1.152921504606847e18
        previous = current * 8.673617379884035e-19 if large else current
        current = following * 8.673617379884035e-19 if large else following
        scaled = scaled + math.where(large, 60.0, 0.0)
        index = index + 1.0
    zero = _zero_like(x)
    reached = (_leading_power(n, x) if x == x else current) if x - x != 0.0 else _restored(current, scaled)
    return zero if n < 0 else zero + 1.0 if n == 0 else reached
