from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def rel_entr[F: fp](x: F, y: F) -> F:
    """x * log(x / y) for positive x and y, through log1p((x - y) / y) within half of y, and through log(x / y) beyond;
    zero for x zero and y not below zero; infinity when x or y is below zero, or x is positive and y is zero; NaN when
    either is NaN (scipy rel_entr).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 4 ulp.
    """
    near = x * math.log1p((x - y) / y)
    ratio = x / y
    far = x * math.where(ratio > 1e-30 and ratio < 1e30, math.log(ratio), math.log(x) - math.log(y))
    return math.where(
        math.isnan(x) or math.isnan(y),
        math.nan,
        math.where(
            x < 0.0 or y < 0.0,
            math.inf,
            math.where(x == 0.0, 0.0, math.where(y == 0.0, math.inf, math.where(math.abs(x - y) < 0.5 * y, near, far))),
        ),
    )
