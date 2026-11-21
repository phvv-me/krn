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
    v = math.where(near, (90.0 - a) / 180.0, a / 180.0)
    sine_v = math.sinpi(v)
    cosine_v = math.cospi(v)
    sign = math.where(r < 0.0, r * 0.0 - 1.0, r * 0.0 + 1.0)
    sine = sign * math.where(near, cosine_v, sine_v)
    cosine = math.where(near, sine_v, cosine_v)
    tangent = sign * math.where(near, cosine_v / sine_v, sine_v / cosine_v)
    cotangent = sign * math.where(near, sine_v / cosine_v, cosine_v / sine_v)
    return sine, cosine, tangent, cotangent
