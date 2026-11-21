from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._i1_series import _i1_series
from ._i1e_above_8 import _i1e_above_8


@Unary
@operation
def i1[F: fp](x: F) -> F:
    """The modified Bessel function of order 1, I1, odd, zero at zero, infinite from about 91, and NaN at
    infinity (scipy i1). e**|x| is split at 88, so float32 does not overflow before I1 does.

    Approximate, measured on apple_m4 over the float32 study sample: 2.6 ulp (neon 2.6).
    """
    ax = math.abs(x)
    series = _i1_series(ax)
    head = math.where(ax <= 88.0, ax, 88.0)
    above = math.exp(head) * (math.exp(ax - head) * _i1e_above_8(ax))
    value = math.where(ax == math.inf, math.nan, math.where(ax <= 8.0, series, above))
    return math.where(x < 0.0, -value, value)
