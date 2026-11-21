from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._beta_stirling import _beta_stirling


@Binary
@operation
def betaln[F: fp](a: F, b: F) -> F:
    """log(beta(a, b)) for a > 0 and b > 0, and plus infinity when one operand is zero and neither is negative, as
    scipy's; any other argument gives NaN. With s = a + b, the Stirling form (a - 1/2) log(a / s) + (b - 1/2) log(b / s)
    + (log(2 pi) - log s) / 2 + c(a) + c(b) - c(s) (see _beta_stirling) replaces the three log-gammas, so no large
    log-gamma value meets another; the log of the larger ratio is log1p of minus the smaller over s. Its error is
    absolute, a few roundings of terms of order one: on neon in float64 at most 3.3 units of the value where
    |betaln| > 0.5, and 1e-16 absolute near its zero at a = b = 1, where it is exactly 0."""
    total = a + b
    left = (a - 0.5) * math.where(b <= a, math.log1p(-b / total), math.log(a / total))
    right = (b - 0.5) * math.where(a <= b, math.log1p(-a / total), math.log(b / total))
    constant = 0.9189385332046727 - 0.5 * math.log(total)
    value = left + right + constant + (_beta_stirling(a) + _beta_stirling(b) - _beta_stirling(total))
    # beta(1, b) is 1 / b, so an operand of 1 leaves minus the log of the other, and betaln(1, 1) is an exact zero
    value = math.where(a == 1.0, 0.0 - math.log(b), math.where(b == 1.0, 0.0 - math.log(a), value))
    value = math.where((a == 0.0) or (b == 0.0), a * 0.0 + math.inf, value)
    return math.where((a >= 0.0) and (b >= 0.0), value, math.nan)
