from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32
from ...types.numbers.integer import i32


@kernel
def _sin_cos_lanes[F: f32](x: F) -> tuple[f32, f32]:
    """The sine and the cosine in f32 with no call and no branch, from one reduction, for a size up to 2**18.

    x is n pi/2 + r with n whole and r within pi/4: pi/2 is taken off in 4 parts, the first of 8 bits and the second
    of 11, so the first difference is exact. The fourth part is what keeps an operand beside a multiple of pi, where
    the 3 before it leave 5.8 places at sizes up to 256 and hundreds past it. The sine of r is the odd series through
    r**9 and its cosine a minimax polynomial through r**8 (the coefficients of Cephes' `cosf`; the series cut there
    is 0.4 places off at pi/4); n, read from the bits of n + 1.5 * 2**23, picks which is the sine of x and which its
    cosine, and their signs. The sine of a zero is that zero, so its sign stays, and an infinity or a NaN gives NaNs.
    The sine, measured on an RTX 4090 and on an Apple M4 GPU at every f32 value of each binade from 2**-2 up: within
    1.49 places below 2**18, as libdevice's `sinf` is, then 1.54, 1.67 and 1.95 in the 3 binades to 2**21, and 2.92
    in the next, where n runs out of bits."""
    n = math.rint(x * 0.6366197723675814)
    coarse = math.fma(n, -0.0004837512969970703, math.fma(n, -1.5703125, x))
    r = math.fma(n, 1.7151245100058819e-15, math.fma(n, -7.549790126404332e-08, coarse))
    s = r * r
    odd = math.fma(s, 2.7557319223985893e-06, -0.0001984126984126984, s, 0.008333333333333333)
    sine = math.fma(r * s, math.fma(odd, s, -0.16666666666666666), r)
    even = math.fma(s, 2.443315711809948e-05, -1.388731625493765e-03, s, 4.166664568298827e-02)
    cosine = math.fma(s, math.fma(even, s, -0.5), 1.0)
    whole = (math.bitcast(n + 12582912.0, i32) & 0x7FFFFF) - 4194304
    along = math.where((whole & 1) != 0, cosine, sine)
    across = math.where((whole & 1) != 0, sine, cosine)
    turned = math.where((whole & 2) != 0, -along, along)
    return math.where(x == 0.0, x, turned), math.where(((whole + 1) & 2) != 0, -across, across)
