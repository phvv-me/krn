from ...types.numbers.integer import i64
from ._base import f64, kernel, math


@kernel
def _exp_double[D: f64](d: D) -> f64:
    """e**d in f64 with no call and no branch, for d from -708 to 709: within 2e-10 of the value, in ratio."""
    n = math.rint(d * 1.4426950408889634)
    r = math.fma(n, -2.3190468138462996e-17, math.fma(n, -0.6931471805599453, d))
    high = math.fma(r, 2.48015873015873e-05, 0.0001984126984126984, r, 0.001388888888888889)
    tail = math.fma(high, r, 0.008333333333333333, r, 0.041666666666666664)
    p = math.fma(tail, r, 0.16666666666666666, r, 0.5, r * r, r) + 1.0
    whole = (math.bitcast(n + 6755399441055744.0, i64) & 0xFFFFFFFFFFFFF) - 2251799813685248
    return p * math.bitcast((whole + 1023) << 52, f64)
