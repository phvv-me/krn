from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _digamma_positive[F: fp](z: F) -> F:
    """psi(z) for z > 0: recurrence steps move z up to a limit, then the asymptotic series in 1 / z through the term in
    1 / z**14. The limit is 12 in double precision, where the omitted term is below 1e-17, and 6 in single precision,
    where the omitted term is below 1e-12 and every step costs a rounding."""
    one = z * 0.0 + 1.0
    limit = math.where(math.nextafter(one, math.inf) - one < 1e-10, z * 0.0 + 12.0, z * 0.0 + 6.0)
    shift = z * 0.0
    y = z
    for _ in range(12):
        below = y < limit
        shift = shift - math.where(below, 1.0 / y, z * 0.0)
        y = math.where(below, y + 1.0, y)
    inverse = 1.0 / y
    squared = inverse * inverse
    tail = 0.021092796092796094 - squared * 0.08333333333333333
    tail = 0.007575757575757576 - squared * tail
    tail = 0.004166666666666667 - squared * tail
    tail = 0.003968253968253968 - squared * tail
    tail = 0.008333333333333333 - squared * tail
    series = 0.08333333333333333 - squared * tail
    return shift + math.log(y) - 0.5 * inverse - squared * series


@Unary
@operation
def digamma[F: fp](x: F) -> F:
    """The digamma function psi(x) = gamma'(x) / gamma(x): below 0.5 the reflection psi(1 - x) - pi / tan(pi x), with x
    first reduced to [-1/2, 1/2] so the tangent keeps its digits near a negative integer, and above it the recurrence
    with the asymptotic series. Zero gives minus infinity, a negative integer gives NaN as scipy's psi does, an infinite
    x gives infinity, and a NaN gives NaN."""
    reflected = x < 0.5
    base = _digamma_positive(math.where(reflected, 1.0 - x, x))
    value = math.where(reflected, base - 3.141592653589793 / math.tanpi(x - math.rint(x)), base)
    negative_pole = (x < 0.0) and (x == math.floor(x))
    return math.where(negative_pole, math.nan, math.where(x == math.inf, x, value))
