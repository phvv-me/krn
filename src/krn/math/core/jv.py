from ._base import Binary, fp, math, operation
from ._jy_guarded import _jy_guarded


@Binary
@operation
def jv[F: fp](v: F, x: F) -> F:
    """The Bessel function of the first kind of real order v (scipy jv), for any positive x: for |v| at most 255.5 the
    order recurrence and the Temme and Steed route up to x = 300, and the Hankel expansion with forward recurrences
    beyond; above it Debye's expansion for x at most |v| / 2, where J is exponentially small (0 where it leaves the
    float range), and NaN beyond."""
    one = math.abs(math.copysign(1.0, x))
    j, _ = _jy_guarded(one * v, one * x)
    lowest = math.j0(x) if v == 0.0 else v * math.j1(x)
    taken = (x - x == 0.0) and (math.abs(v) <= 1.0) and (v == math.rint(v))
    return lowest if taken else j
