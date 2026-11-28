from ._base import f32, i32, kernel, math


@kernel
def _sin_cos_lanes[F: f32](x: F) -> tuple[f32, f32]:
    """The sine and the cosine in f32 with no call and no branch, from one reduction, for a size up to 2**18."""
    n = math.rint(x * 0.6366197723675814)
    coarse = math.fma(n, -0.0004837512969970703, math.fma(n, -1.5703125, x))
    r = math.fma(n, 1.7151245100058819e-15, math.fma(n, -7.549790126404332e-08, coarse))
    s = r * r
    odd = math.fma(s, 2.7557319223985893e-06, -0.0001984126984126984, s, 0.008333333333333333)
    sine = math.fma(r * s, math.fma(odd, s, -0.16666666666666666), r)
    even = math.fma(s, 2.443315711809948e-05, -1.388731625493765e-03, s, 4.166664568298827e-02)
    cosine = math.fma(s, math.fma(even, s, -0.5), 1.0)
    whole = (math.bitcast(n + 12582912.0, i32) & 0x7FFFFF) - 4194304
    along = cosine if (whole & 1) != 0 else sine
    across = sine if (whole & 1) != 0 else cosine
    turned = -along if (whole & 2) != 0 else along
    return x if x == 0.0 else turned, -across if ((whole + 1) & 2) != 0 else across
