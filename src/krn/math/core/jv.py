"""The Bessel functions of the first and second kind of real order, J(v, x) and Y(v, x), of `krn.math` (scipy jv and
yv), for |v| at most 255.5 and any positive x, and above that order for x at most |v| / 2 (Debye's expansion, the
exponential region). The order is reduced to mu = v - nl with |mu| at most 1/2 (nl
the nearest integer). At mu, Y comes from Temme's series below x = 2 (Temme 1975, with gam1 and gam2 of
`_temme_gammas`) and from Steed's continued fraction above, evaluated in complex arithmetic at z = -i x. The ratios
J(k + 1) / J(k) come from the downward recurrence started 400 orders above mu, where J is positive, so the sign of J at
mu is known. Y rises from mu to nu by the forward recurrence, which is stable for Y, and J at nu follows from the
Wronskian J(nu) = (2 / (pi x)) / (r_nu Y(nu) - Y(nu + 1)) with r_nu = J(nu + 1) / J(nu), so no product of ratios is
formed and no quantity divides by a J that vanishes (a zero of J(k) for k below nu makes its ratio infinite, which is
never multiplied). The reflections J(-a) = cos(a pi) J(a) - sin(a pi) Y(a) and Y(-a) = sin(a pi) J(a) + cos(a pi) Y(a)
give negative orders (DLMF 10.4.6)."""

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
    # at the orders 0, 1 and -1 and a finite x, the functions of that order: they factor their first zeros out
    # exactly, where the recurrence loses the digits of a value next to a zero
    lowest = math.where(v == 0.0, math.j0(x), v * math.j1(x))
    taken = (x - x == 0.0) and (math.abs(v) <= 1.0) and (v == math.rint(v))
    return math.where(taken, lowest, j)
