from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Unary
@operation
def entr[F: fp](x: F) -> F:
    """-x * log(x) for x above zero, zero at zero (either sign), -infinity below zero, and NaN for NaN (scipy entr).

    Precise, measured on apple_m4 over a dense grid of float32 values: 2 ulp.
    """
    return math.where(
        x > 0.0,
        -x * math.log(x),
        math.where(x == 0.0, 0.0, math.where(x < 0.0, -math.inf, math.nan)),
    )
