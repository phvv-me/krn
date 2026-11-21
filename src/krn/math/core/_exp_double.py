from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f64
from ...types.numbers.integer import i64


@kernel
def _exp_double[D: f64](d: D) -> f64:
    """e**d in f64 with no call and no branch, for d from -708 to 709: within 2e-10 of the value, in ratio.

    d is n ln 2 + r with n whole and r within half of ln 2, ln 2 taken off in 2 parts. e**r is the series through
    r**8, which is what bounds the error, and 2**n is put in by its bits. n is read from the bits of
    n + 1.5 * 2**52, not converted, since a conversion of a float to an integer carries a check, which keeps a loop
    out of lanes. The result is for rounding to f32, where it is within 0.503 places."""
    n = math.rint(d * 1.4426950408889634)
    r = math.fma(n, -2.3190468138462996e-17, math.fma(n, -0.6931471805599453, d))
    high = math.fma(r, 2.48015873015873e-05, 0.0001984126984126984, r, 0.001388888888888889)
    tail = math.fma(high, r, 0.008333333333333333, r, 0.041666666666666664)
    p = math.fma(tail, r, 0.16666666666666666, r, 0.5, r * r, r) + 1.0
    whole = (math.bitcast(n + 6755399441055744.0, i64) & 0xFFFFFFFFFFFFF) - 2251799813685248
    return p * math.bitcast((whole + 1023) << 52, f64)
