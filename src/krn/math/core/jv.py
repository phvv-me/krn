from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._jy_guarded import _jy_guarded


@Binary
@operation
def jv[F: fp](v: F, x: F) -> F:
    """The Bessel function of the first kind of real order v (scipy jv), for any positive x: for |v| at most 255.5 the
    order recurrence and the Temme and Steed route up to x = 300, and the Hankel expansion with forward recurrences
    beyond; above it Debye's expansion for x at most |v| / 2, where J is exponentially small (0 where it leaves the
    float range), and NaN beyond. It is NaN at NaN, and at negative x except for integer v, where
    J(v, -x) = (-1)**v J(v, x). At x = +infinity it is 0 (the limit; scipy gives NaN there).

    Approximate, measured against mpmath over orders from -255.5 to 255.5 and x from 1e-3 to 3000: the error is at most
    3.6e-15 of the local amplitude sqrt(J**2 + Y**2) on neon (float64, the large-x part at 3.6e-15 as well) and 3.6e-6
    on apple_m4 (float32). In float32 the reflection for a negative order needs Y(|v|, x), which overflows past the
    float32 range, so J(-40.1, 3) is not representable there (its value is 2.7e38). Above 255.5 and up to x = |v| / 2
    it agrees with scipy to 2.4e-8 relative in float64 on neon for orders 256 to 2048 (the worst at x = |v| / 2).
    """
    one = math.abs(math.copysign(1.0, x))
    j, _ = _jy_guarded(one * v, one * x)
    lowest = math.where(v == 0.0, math.j0(x), v * math.j1(x))
    taken = (x - x == 0.0) and (math.abs(v) <= 1.0) and (v == math.rint(v))
    return math.where(taken, lowest, j)
