from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32, f64
from ...types.numbers.integer import i64


@kernel
def _sin_cos_wide[F: f32](x: F) -> tuple[f64, f64]:
    """The sine and the cosine of an f32, in f64, with no call and no branch, from one reduction, up to 1e15.

    x is n pi/2 + r with n whole and r within pi/4: pi/2 is taken off in 2 parts of f64, the first difference exact,
    so r keeps its digits next to a multiple of pi, where a reduction in f32 loses them. The sine of r is the odd
    series through r**9 and its cosine the even one through r**10; n, read from the bits of n + 1.5 * 2**52, picks
    which of them is the sine of x and which its cosine, and their signs. Each rounds to f32 within 0.53 places. The
    sine of a zero is that zero. Past 1e15 n is no whole number an f64 holds beside the bits below it, so the caller
    keeps its other route."""
    d = x.to(f64)
    n = math.rint(d * 0.6366197723675814)
    r = math.fma(n, -6.123233995736766e-17, math.fma(n, -1.5707963267948966, d))
    z = r * r
    odd = math.fma(z, 2.7557319223985893e-06, -0.0001984126984126984, z, 0.008333333333333333)
    sine = math.fma(r * z, math.fma(odd, z, -0.16666666666666666), r)
    even = math.fma(z, -2.755731922398589e-07, 2.48015873015873e-05, z, -0.001388888888888889)
    cosine = math.fma(z, math.fma(even, z, 0.041666666666666664, z, -0.5), 1.0)
    whole = (math.bitcast(n + 6755399441055744.0, i64) & 0xFFFFFFFFFFFFF) - 2251799813685248
    along = math.where((whole & 1) != 0, cosine, sine)
    across = math.where((whole & 1) != 0, sine, cosine)
    turned = math.where((whole & 2) != 0, -along, along)
    return math.where(d == 0.0, d, turned), math.where(((whole + 1) & 2) != 0, -across, across)
