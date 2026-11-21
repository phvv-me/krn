from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _miller_j01[F: fp](x: F) -> tuple[F, F]:
    """J0(x) and J1(x) for 8 below x at most 30 by Miller's backward recurrence from order 80: f_(k-1) = (2k/x) f_k -
    f_(k+1), normalized by J0 + 2 sum of J_(2j) = 1. The step divides once: multiplying by 1/x is less accurate in both
    float64 and float32. The stored values are scaled by 2**-100 whenever they pass 1e30, which keeps float32 in range;
    the scaling multiplies numerator and denominator alike."""
    one = x * 0.0 + 1.0
    f_above = x * 0.0
    f = x * 0.0 + 1e-30
    total = x * 0.0
    sign = x * 0.0 - 1.0
    for j in range(79):
        k = 80 - j
        below = (2 * k) / x * f - f_above
        total = total + (1.0 + sign) * below
        sign = sign * -1.0
        f_above = f
        f = below
        scale = math.where(math.abs(below) > 1e30, 7.888609052210118e-31, one)
        f = f * scale
        f_above = f_above * scale
        total = total * scale
    f1 = f
    f0 = 2.0 / x * f1 - f_above
    total = total + f0
    return f0 / total, f1 / total
