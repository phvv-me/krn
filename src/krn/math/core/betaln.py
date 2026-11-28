from ._base import Binary, fp, math, operation
from ._beta_stirling import _beta_stirling


@Binary
@operation
def betaln[F: fp](a: F, b: F) -> F:
    """log(beta(a, b)) for a > 0 and b > 0, and plus infinity when one operand is zero and neither is negative, as
    scipy's; any other argument gives NaN."""
    total = a + b
    left = (a - 0.5) * (math.log1p(-b / total) if b <= a else math.log(a / total))
    right = (b - 0.5) * (math.log1p(-a / total) if a <= b else math.log(b / total))
    constant = 0.9189385332046727 - 0.5 * math.log(total)
    value = left + right + constant + (_beta_stirling(a) + _beta_stirling(b) - _beta_stirling(total))
    value = 0.0 - math.log(b) if a == 1.0 else 0.0 - math.log(a) if b == 1.0 else value
    value = a * 0.0 + math.inf if (a == 0.0) or (b == 0.0) else value
    return math.where((a >= 0.0) and (b >= 0.0), value, math.nan)
