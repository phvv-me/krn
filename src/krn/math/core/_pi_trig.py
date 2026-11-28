from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _pi_trig[F: fp](r: F) -> tuple[F, F, F, F]:
    """sin, cos, tan and cot of pi r / 180 for r in [-90, 90] degrees. Beyond 45 degrees each comes from the
    complementary angle, (90 - |r|) / 180, whose numerator is exact, so the function that is small there keeps its
    relative accuracy (dividing by 180 first would round the distance to a pole, and with it the digits of the small
    value)."""
    a = math.abs(r)
    near = a > 45.0
    v = (90.0 - a) / 180.0 if near else a / 180.0
    sine_v = math.sinpi(v)
    cosine_v = math.cospi(v)
    sign = r * 0.0 - 1.0 if r < 0.0 else r * 0.0 + 1.0
    sine = sign * (cosine_v if near else sine_v)
    cosine = sine_v if near else cosine_v
    tangent = sign * (cosine_v / sine_v if near else sine_v / cosine_v)
    cotangent = sign * (sine_v / cosine_v if near else cosine_v / sine_v)
    return sine, cosine, tangent, cotangent
