from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32
from ...types.numbers.integer import i32


@kernel
def _exp_lanes[F: f32](x: F) -> f32:
    """e**x in f32 with no call and no branch, so a loop over it runs in SIMD lanes; within 1.01 places of f32.

    x is n ln 2 + r with n whole and r within half of ln 2: e**r is 1 + r + r**2 times a minimax polynomial of
    degree 5 (the coefficients of Cephes' `expf`), and 2**n is put in by its bits, in 2 factors, so a result below the
    normal range is reached without leaving it early and one past the largest float is an infinity. n is read from the
    bits of n + 1.5 * 2**23, not converted: a conversion of a float to an integer carries a check, which keeps a loop
    out of lanes. A NaN is returned as it is."""
    v = math.clip(math.where(x == x, x, 0.0), -104.0, 89.0)
    n = math.rint(v * 1.4426950408889634)
    r = math.fma(n, -1.4286068203094173e-06, math.fma(n, -0.693145751953125, v))
    tail = math.fma(r, 1.9875691500e-4, 1.3981999507e-3, r, 8.3334519073e-3, r, 4.1665795894e-2)
    p = math.fma(tail, r, 1.6666665459e-1, r, 5.0000001201e-1, r * r, r) + 1.0
    whole = (math.bitcast(n + 12582912.0, i32) & 0x7FFFFF) - 4194304
    half = whole >> 1
    scaled = p * math.bitcast((half + 127) << 23, f32) * math.bitcast((whole - half + 127) << 23, f32)
    return math.where(x == x, scaled, x)
