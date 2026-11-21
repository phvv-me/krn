from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f64
from ...types.numbers.integer import i64


@kernel
def _exp_f64_lanes[D: f64](x: D) -> f64:
    """e**x in f64 with no call and no branch, so a loop over it runs in SIMD lanes; within 0.89 places of f64.

    x is n ln 2 + r with n whole and r within half of ln 2, ln 2 taken off in 2 parts. e**r is the series through
    r**13, and 2**n is put in by its bits, in 2 factors, so a result below the normal range is reached without
    leaving it early and one past the largest float is an infinity. n is read from the bits of n + 1.5 * 2**52, not
    converted, since a conversion of a float to an integer carries a check, which keeps a loop out of lanes. A NaN
    is returned as it is."""
    v = math.clip(math.where(x == x, x, 0.0), -746.0, 710.0)
    n = math.rint(v * 1.4426950408889634)
    r = math.fma(n, -1.9082149292705877e-10, math.fma(n, -0.6931471803691238, v))
    a = math.fma(r, 1.6059043836821613e-10, 2.08767569878681e-09, r, 2.505210838544172e-08)
    b = math.fma(a, r, 2.755731922398589e-07, r, 2.7557319223985893e-06, r, 2.48015873015873e-05)
    c = math.fma(b, r, 0.0001984126984126984, r, 0.001388888888888889, r, 0.008333333333333333)
    tail = math.fma(c, r, 0.041666666666666664, r, 0.16666666666666666)
    p = math.fma(tail, r, 0.5, r * r, r) + 1.0
    whole = (math.bitcast(n + 6755399441055744.0, i64) & 0xFFFFFFFFFFFFF) - 2251799813685248
    half = whole >> 1
    scaled = p * math.bitcast((half + 1023) << 52, f64) * math.bitcast((whole - half + 1023) << 52, f64)
    return math.where(x == x, scaled, x)
