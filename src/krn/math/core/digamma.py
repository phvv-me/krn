from ..._internals.forms import RealVersioned
from ._base import NV, Apple, f32, fp, math, operation

STEPS = 6
LIMIT = 6.0
SERIES_F32 = (0.08333333333333333, -0.008333333333333333, 0.003968253968253968)
RISING = (0.0, 120.0, 274.0, 225.0, 85.0, 15.0, 1.0)  # y (y + 1) (y + 2) (y + 3) (y + 4) (y + 5), by rising powers
RISING_SLOPE = (120.0, 548.0, 675.0, 340.0, 75.0, 6.0)  # its derivative
PI = 3.141592653589793
SERIES = (0.08333333333333333, -0.008333333333333333, 0.003968253968253968, -0.004166666666666667, 0.007575757575757576)


@operation
def _digamma_positive[F: fp](z: F) -> F:
    """psi(z) for z > 0: recurrence steps move z up to a limit, then the asymptotic series in 1 / z through the term in
    1 / z**14."""
    one = z * 0.0 + 1.0
    limit = z * 0.0 + 12.0 if math.nextafter(one, math.inf) - one < 1e-10 else z * 0.0 + 6.0
    shift = z * 0.0
    y = z
    for _ in range(12):
        below = y < limit
        shift = shift - (1.0 / y if below else z * 0.0)
        y = y + 1.0 if below else y
    inverse = 1.0 / y
    squared = inverse * inverse
    tail = 0.021092796092796094 - squared * 0.08333333333333333
    tail = 0.007575757575757576 - squared * tail
    tail = 0.004166666666666667 - squared * tail
    tail = 0.003968253968253968 - squared * tail
    tail = 0.008333333333333333 - squared * tail
    series = 0.08333333333333333 - squared * tail
    return shift + math.log(y) - 0.5 * inverse - squared * series


@RealVersioned
@operation
def digamma[F: fp](x: F) -> F:
    """The digamma function psi(x) = gamma'(x) / gamma(x), as scipy's psi."""
    reflected = x < 0.5
    base = _digamma_positive(1.0 - x if reflected else x)
    value = base - 3.141592653589793 / math.tanpi(x - math.rint(x)) if reflected else base
    negative_pole = (x < 0.0) and (x == math.floor(x))
    return math.where(negative_pole, math.nan, x if x == math.inf else value)


@digamma.on(NV)
def _(x: f32):
    """psi of an f32 on an NVIDIA GPU. Below LIMIT the six steps up are one division: the sum of 1 / (y + i) for i
    below 6 is P'(y) / P(y) for P(y) = y (y + 1) ... (y + 5), whose coefficients are all positive, so nothing cancels.
    From LIMIT on, the series through 1 / y**6 is within half an ulp of an f32."""
    y = x if x >= 0.5 else 1.0 - x
    low = y < LIMIT
    steps = math.poly(y, RISING_SLOPE) / math.poly(y, RISING)
    y = y + 6.0 if low else y
    inverse = 1.0 / y
    squared = inverse * inverse
    direct = math.log(y) - 0.5 * inverse - squared * math.poly(squared, SERIES_F32) - (steps if low else 0.0)
    reflected = direct - PI / math.tanpi(x - math.rint(x))
    pole = x < 0.0 and x == math.floor(x)
    return math.nan if pole else (x if x == math.inf else (direct if x >= 0.5 else reflected))


@digamma.on(Apple, method="approx")
def _(x: f32):
    """The approximate psi of an f32 on an Apple GPU: STEPS steps up to LIMIT, then its series."""
    y = x if x >= 0.5 else 1.0 - x
    shift = y * 0.0
    for _ in range(STEPS):
        low = y < LIMIT
        shift = shift - 1.0 / y if low else shift
        y = y + 1.0 if low else y
    squared = 1.0 / (y * y)
    direct = shift + math.log(y) - 0.5 / y - squared * math.poly(squared, SERIES)
    reflected = direct - PI / math.tanpi(x - math.rint(x))
    pole = x < 0.0 and x == math.floor(x)
    return math.nan if pole else (x if x == math.inf else (direct if x >= 0.5 else reflected))
